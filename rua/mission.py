"""Goal-driven tabletop tasks. Dispatch one verified skill at a time in simulation only."""
import math
import uuid
from copy import deepcopy


def goals_for(payload, env):
    goals = payload.get("goals")
    if not isinstance(goals, list) or not 1 <= len(goals) <= len(env.objects):
        raise ValueError("Expected one goal per distinct object")
    rules = {}
    for g in goals:
        if not isinstance(g, dict) or set(g) - {"obj_id", "zone_id", "after", "inspect"}:
            raise ValueError("Unknown goal fields")
        oid, zone = g.get("obj_id"), g.get("zone_id")
        after = g.get("after", [])
        if (oid not in env.objects or oid in rules or zone not in env.zones
                or not isinstance(after, list) or len(after) > len(goals)
                or type(g.get("inspect", False)) is not bool):
            raise ValueError("Invalid or duplicate goal")
        rules[oid] = dict(zone_id=zone, after=list(after), inspect=g.get("inspect", False))
    done = set()
    while len(done) < len(rules):
        ready = {k for k, v in rules.items() if set(v["after"]) <= done} - done
        if not ready:
            raise ValueError("Unknown or cyclic dependency")
        done |= ready
    return rules


def plan(rules, env, positions, inspected=(), held=None, margin=0.):
    """Recompute state predicates and prefer moves that vacate another destination."""
    missing = sorted(set(rules)-set(positions))
    if missing:
        return dict(status="unknown", missing=missing, satisfied=[], steps=[])
    inside = {}
    for oid, rule in rules.items():
        zone = env.zones[rule["zone_id"]]
        inside[oid] = held != oid and all(
            abs(positions[oid][i]-zone.center[i]) <= zone.size[i]*.5-margin for i in (0, 1))
    done = {k for k, v in inside.items() if v}
    satisfied = sorted(done)
    order = []
    while len(done) < len(rules):
        ready = [k for k, v in rules.items() if k not in done and set(v["after"]) <= done]
        def priority(k):
            frees = any(other != k and other not in done and
                        env.zones[v["zone_id"]].contains(positions[k]) for other, v in rules.items())
            return (k != held, not frees, k)
        oid = min(ready, key=priority)
        rule = rules[oid]
        if rule["inspect"] and oid not in inspected and oid != held:
            order.append(dict(name="inspect_object", args=dict(obj_id=oid)))
        order.append(dict(name="place_held" if held == oid else "pick_and_place",
                          args=dict(obj_id=oid, zone_id=rule["zone_id"])))
        done.add(oid)
    return dict(status="pending" if order else "satisfied", steps=order, satisfied=satisfied)


def settled(rules, env, obs):
    """Physical end predicates shared by the online and independent playback checks."""
    for oid, rule in rules.items():
        obj = obs["objects"].get(oid)
        z = env.zones[rule["zone_id"]]
        if (not obj or obj["grasped"] or not obj.get("visible", True)
                or not all(abs(obj["pos"][i]-z.center[i]) <= z.size[i]*.5 for i in (0, 1))
                or not math.hypot(*obj["vel"]) <= .025
                or not obj["pos"][2] <= obj["height"]*.5+.01):
            return False
    return bool(rules)


class Mission:
    MAX_ATTEMPTS = 3

    def __init__(self):
        self.status = "idle"
        self.id = None
        self.reason = ""
        self.current = None
        self.rules = {}
        self.inspected = {}
        self.attempts = {}
        self.satisfied = []
        self.steps = []
        self.stable = 0
        self.revision = None
        self.ticks = 0
        self.started = 0.
        self.retry_at = 0.
        self.replans = 0

    def snapshot(self):
        return deepcopy(dict(id=self.id, status=self.status, reason=self.reason, goals=self.rules,
                             attempts=self.attempts, replans=self.replans, stable=self.stable,
                             satisfied=self.satisfied, remaining=self.steps,
                             skill_id=self.current.skill_id if self.current else None))

    def event(self, rt, reason, **fields):
        self.reason = reason
        rt.episode.record("mission", mission_id=self.id, status=self.status, detail=reason, **fields)

    def finish(self, rt, status, reason):
        self.current = None
        self.status = status
        self.event(rt, reason)

    def start(self, rt, payload):
        rules = goals_for(payload, rt.env)
        if (rt.hardware.driver is not None or any(d.driver is not None for d in
                (rt.desktop_robot, rt.dexhand, rt.quadruped)) or rt.agent.motion_blocked
                or rt.agent.is_busy() or rt.agent.has_suspended() or rt.agent.nudge_target is not None
                or self.status == "running" or not rt.terrain.spec.table_visible
                or rt.env.held_object_id is not None or rt._active_demo):
            raise RuntimeError("Mission requires idle tabletop simulation")
        self.__init__()
        self.id = uuid.uuid4().hex
        self.rules = rules
        self.started = rt.env.sim_time
        self.status = "running"
        self.revision = rt.agent.invalidate_plans()
        self.event(rt, "START", goals=deepcopy(rules))
        self.advance(rt, rt.world_snapshot(), preview=True)
        return self.snapshot()

    def cancel(self, rt, reason="CANCELLED"):
        if self.status == "running":
            if self.revision == rt.agent.intent_revision and rt.agent.is_busy():
                rt.agent.suspend_active(reason, estop=True)
                rt.agent.suspended_task = None
                rt.agent.suspended_queue.clear()
            self.finish(rt, "cancelled", reason)

    def advance(self, rt, world, preview=False):
        if self.status != "running":
            return
        agent = rt.agent
        if (rt.hardware.driver is not None or "device_adapter" in world.sources.values()
                or world.sources["arm"] != "simulation" or not rt.terrain.spec.table_visible):
            self.cancel(rt, "SOURCE_CHANGED")
            return
        if agent.motion_blocked or self.revision != agent.intent_revision:
            self.finish(rt, "cancelled", "INTERRUPTED")
            return
        self.ticks += 1
        if rt.env.sim_time - self.started > 120 or self.ticks > 7200:
            self.cancel(rt, "MISSION_TIMEOUT")
            return
        obs = world.observation
        pos = {k: v["pos"] for k, v in obs["objects"].items() if v.get("visible", True)}
        if agent.is_busy() or rt.env.sim_time < self.retry_at:
            return
        if self.current:
            task, self.current = self.current, None
            oid = task.args.get("obj_id")
            if not task.postcondition_verified:
                if (not task.failure_reason or obs["robot"]["held_object"] or
                        not task.failure_reason.startswith(("POSTCONDITION_FAILED", "GRASP_VERIFICATION_FAILED",
                                                            "GRASP_OBSERVATION_LOST", "TARGET_BLOCKED"))):
                    self.finish(rt, "failed", task.failure_reason or "UNVERIFIED")
                    return
                self.inspected.pop(oid, None)
                self.replans += 1
                self.retry_at = rt.env.sim_time + .4
                self.event(rt, "REPLAN_AFTER_FAILURE", skill_id=task.skill_id, cause=task.failure_reason)
                return
            if task.name == "inspect_object" and oid in pos:
                self.inspected[oid] = list(pos[oid])
            self.event(rt, "VERIFIED", skill_id=task.skill_id)
        self.inspected = {k: p for k, p in self.inspected.items() if k in pos and math.dist(p, pos[k]) < .025}
        decision = plan(self.rules, rt.env, pos, self.inspected, obs["robot"]["held_object"])
        if decision["status"] == "unknown":
            self.finish(rt, "failed", "MISSING_EVIDENCE")
            return
        lost = sorted(set(self.satisfied)-set(decision["satisfied"]))
        if lost:
            self.replans += 1
            self.event(rt, "GOAL_INVALIDATED", objects=lost)
        self.steps, self.satisfied = decision["steps"], decision["satisfied"]
        if not self.steps:
            if preview:
                return
            self.stable = self.stable+1 if settled(self.rules, rt.env, obs) else 0
            if self.stable >= 10:
                self.finish(rt, "succeeded", "STABLE_GOALS")
            return
        self.stable = 0
        spec = self.steps[0]
        key = spec["name"] + "/" + spec["args"]["obj_id"]
        if self.attempts.get(key, 0) >= self.MAX_ATTEMPTS:
            self.finish(rt, "failed", "RETRY_LIMIT")
            return
        if not agent.execute_skill_program([spec])["ok"] or not agent.active_task:
            self.finish(rt, "failed", "COMPILATION_FAILED")
            return
        self.revision = agent.intent_revision
        self.current = agent.active_task
        self.attempts[key] = self.attempts.get(key, 0)+1
        self.event(rt, "DISPATCH", skill_id=self.current.skill_id, skill=self.current.name,
                   attempt=self.attempts[key], obj_id=spec["args"]["obj_id"])
