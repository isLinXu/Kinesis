"""Bounded arm event log and deterministic offline tabletop command replay."""
from collections import deque
import math
import json
import time
import uuid

from .embodiment import ActionCommand, SimTabletopAdapter
from .mission import settled
from .verification import evidence, verify


def snapshot(obs):
    robot = obs["robot"]
    return {"ee": robot["ee_pos"], "grip": robot["gripper"], "held": robot["held_object"],
            "estop": robot["estop"], "tilt": robot["wrist_tilt"],
            "objects": {k: v["pos"] for k, v in obs["objects"].items()}}


def scene_snapshot(obs):
    robot = obs["robot"]
    return dict(**({"boxes":robot["boxes"]} if "boxes" in robot else {}),
                **({"contacts":robot["contacts"]} if "contacts" in robot else {}), q=robot["joint_angles"], slide=robot["finger_slide"],
                obstacle=obs["obstacle"], slip=robot["slip_event"])


class Episode:
    def __init__(self, capacity=8192, *, physics_version=SimTabletopAdapter.PHYSICS_VERSION):
        self.physics_version = physics_version
        self.visual_seed = None
        self.run_id = uuid.uuid4().hex
        self.events = deque(maxlen=capacity)
        self.reset()

    def reset(self):
        self.id = uuid.uuid4().hex
        self.events.clear()
        self.seq = self.tick = self.revision = 0
        self.simulation = True
        self.shadow = {}
        self.shadow_count = self.visual_changes = 0

    def record(self, kind, **fields):
        self.seq += 1
        self.events.append(dict(seq=self.seq, tick=self.tick, at=time.monotonic(),
                                revision=self.revision, kind=kind, **fields))

    def control(self, kind, revision):
        self.revision = revision
        self.record(kind)

    def verification(self, goal, sample, verdict, final):
        self.record("verify", goal=goal, sample=sample, status=verdict.status,
                    detail=verdict.detail, final=final)

    def failure(self, goal, reason):
        self.record("failure", goal=goal, detail=reason, status="FAIL", final=True)

    def step(self, dt, cmd, obs, task, shadow, world=None):
        source = obs["robot"]["state_source"]
        self.simulation &= source == "simulation"
        if world:
            self.simulation &= "device_adapter" not in world.sources.values()
        self.shadow = shadow
        if shadow:
            self.shadow_count += 1
            self.visual_changes += int(shadow["visual"].get("would_change", False))
        self.record("step", scene=scene_snapshot(obs), dt=dt, command=vars(cmd).copy(), source=source, state=snapshot(obs),
                    skill=task.name if task else None, phase=task.phase if task else None,
                    skill_id=task.skill_id if task else None,
                    target=list(task.target_ee) if task and not task.failure_reason else None,
                    world=world.trace() if world else {}, shadow=shadow)
        self.tick += 1

    def summary(self):
        return dict(schema=1, physics_version=self.physics_version,
                    run_id=self.run_id, episode_id=self.id, simulation=self.simulation,
                    ticks=self.tick, dropped=self.seq-len(self.events), count=self.seq,
                    shadow=self.shadow, shadow_count=self.shadow_count, visual_changes=self.visual_changes)

    def export(self):
        metadata = {} if self.visual_seed is None else {"visual_seed": self.visual_seed}
        return {**self.summary(), **metadata, "events": list(self.events)}


def replay(data, *, perturbation=None):
    """Validate the baseline before running an optional open-loop counterfactual."""
    result = _simulate(data)
    if perturbation is None:
        return result
    tick, oid = perturbation["tick"], perturbation["obj_id"]
    if type(tick) is not int or not 0 <= tick < result["ticks"]:
        raise ValueError("Disturbance tick outside episode")
    if data.get("physics_version") in (4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21):
        raise ValueError("Use a visual trial fault for a seeded experiment")
    if oid not in SimTabletopAdapter().objects:
        raise ValueError("Unknown tabletop object")
    for axis, limit in (("x", .47), ("y", .27)):
        value = perturbation[axis]
        if type(value) not in (int, float) or not math.isfinite(value) or abs(value) > limit:
            raise ValueError("Invalid tabletop coordinate")
    result["branch"] = _simulate(data, perturbation)
    return result


def _simulate(data, perturbation=None):
    """Reapply commands only to a new simulator. Never load or execute a driver."""
    if data["schema"] != 1 or data["dropped"] or data["simulation"] is not True:
        raise ValueError("Expected a complete simulation episode (schema 1)")
    events = data["events"]
    if len(events) != data["count"]:
        raise ValueError("Incomplete episode")
    version = data.get("physics_version", 1)
    if version==21:
        from .consensus_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==20:
        from .shift_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==19:
        from .detail_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==18:
        from .aligned_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==17:
        from .transfer_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==16:
        from .volume_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==15:
        from .goal_session import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==14:
        from .interaction import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==13:
        from .multitask_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version==12:
        from .foundation_task import audit
        return dict(ticks=data["ticks"],results=[],metrics=metrics([]),visual=audit(data))
    if version in (7,8,9,10,11):
        from .visual_scene import StackPanda
        from .stack_task import audit_task, survey, view as stack_view
        if version==11:
            from .visual_scene import VLAPanda
            from .vla_task import observe, audit as audit_vla, FAULTS
            sim = VLAPanda(data["visual_seed"])
        elif version==10:
            from .visual_scene import SemanticPanda
            from .semantic_task import audit_semantic, capture, probe, FAULTS
            sim = SemanticPanda(data["visual_seed"])
        elif version==9:
            from .visual_scene import SpatialPanda
            from .spatial_task import audit_spatial, camera, FAULTS
            sim = SpatialPanda(data["visual_seed"])
        elif version==8:
            from .visual_scene import GraphPanda
            from .graph_task import audit_graph, camera, FAULTS
            sim = GraphPanda(data["visual_seed"])
        else:
            sim = StackPanda(data["visual_seed"])
        if not events or events[-1]["kind"]!="visual_result":
            raise ValueError("Missing stack evidence")
        check = events[-1]
        frames = check["views"]
        if (not 1<=len(frames)<=(361 if version==11 else 11 if version==10 else 21 if version==9 else 10 if version==8 else 7) or frames[0]["tick"]!=(0 if version==11 else 4) or
                type(check["selection"]) is not int or check["selection"] not in (0,1)
                or type(check["success"]) is not bool or check["fault"] not in (FAULTS if version>=8 else (None,"neighbor","drop","blind","occlusion"))):
            raise ValueError("Invalid stack evidence")
        frame_index = 0
    elif version in (4,5,6):
        try:
            from .visual_scene import VisualPanda, ClutterPanda, DensePanda
            sim = (DensePanda if version==6 else ClutterPanda if version>=5 else VisualPanda)(data["visual_seed"])
        except ImportError as e:
            raise ValueError("Visual replay requires mujoco and scipy") from e
    elif version == 3:
        try:
            from .panda_sim import PandaSim
            sim = PandaSim()
        except ImportError as e:
            raise ValueError("MuJoCo replay requires mujoco and scipy") from e
    else:
        sim = SimTabletopAdapter()
    if type(version) is not int or version not in (1, sim.PHYSICS_VERSION):
        raise ValueError("Unsupported simulator version")
    sim.physics_version = version
    visual = None
    if version in (4,5,6):
        from .visual_pick import DEST, proposals, match
        if not events or events[-1]["kind"]!="visual_result":
            raise ValueError("Missing terminal visual evidence")
        check = events[-1]
        frames = check["views"]
        count = len(sim.objects)
        tracks = None
        if (not 1<=len(frames)<=(64 if version>=5 else 10) or frames[0]["tick"]!=0 or type(check["selection"]) is not int
                or check["selection"] not in range(count) or type(check["success"]) is not bool):
            raise ValueError("Invalid visual record")
        frame_index = 0
    results, pending, positions = [], [], []
    missions, active, stable = [], None, 0
    injected = False
    tick = 0
    for seq, event in enumerate(events, 1):
        if event["seq"] != seq or event["tick"] != tick:
            raise ValueError(f"Gap at event {seq}")
        kind = event["kind"]
        if version in (7,8,9,10,11) and frame_index<len(frames) and frames[frame_index]["tick"]==tick:
            progress = int(frame_index>0)
            if version==11:
                x = frames[frame_index]["offset"]
                if x not in (0.,.32,-.32):
                    raise ValueError("invalid VLA camera")
                observed = observe(sim,tick,check["fault"],x)
            elif version==10:
                if frames[frame_index].get("tracking"):
                    observed = dict(tracking=True,objects=probe(sim,check["fault"]))
                else:
                    count = 2 if not frame_index else 4
                    observed = survey(lambda offset:capture(sim,offset),count)
                    observed["expected"] = count
            elif version>=8:
                count = frames[frame_index]["expected"]
                if type(count) is not int or not 2<=count<=4:
                    raise ValueError("invalid expected count")
                observed = survey(lambda offset:camera(sim,offset,check["fault"],progress),count)
                observed["expected"] = count
            else:
                observed = survey(lambda offset:stack_view(sim,offset,check["fault"],progress),4+progress)
            if dict(observed,tick=tick)!=frames[frame_index]:
                raise ValueError("Stack camera divergence")
            frame_index += 1
        if version in (4,5,6) and frame_index<len(frames) and frames[frame_index]["tick"]==tick:
            blind = check["fault"]=="hide" or (check["fault"]=="blind_end" and tick>100)
            loss = check["fault"]=="primary_loss" and tick==7
            rows = [] if blind or loss else proposals(sim.rgbd(),version>=5)
            frame = frames[frame_index]
            if tracks is not None and check.get("policy") in ("risk","contact"):
                from .active_views import choose_camera, fuse
                offset = choose_camera(rows,tracks,sim.ee_pos)
                if offset!=frame.get("offset"):
                    raise ValueError("Camera choice divergence")
                if offset is not None:
                    side = [] if blind else proposals(sim.rgbd(offset=offset),True)
                    rows,recovered = fuse(rows,side,offset,tracks.templates)
                    if side!=frame.get("side") or recovered!=frame.get("recovered"):
                        raise ValueError("Side observation divergence")
            if rows != frames[frame_index]["objects"]:
                raise ValueError(f"Visual divergence at tick {tick}")
            if version>=5 and len(frames[0]["objects"])==count:
                from .table_tracks import TableTracks
                if tracks is None:
                    tracks = TableTracks(rows,check["selection"])
                    expected = tracks.snapshot(0)
                else:
                    stage = frames[frame_index]["stage"]
                    anchor = sim.ee_pos[:2] if stage in ("lift","carry","place") else (
                        DEST if stage in ("release","retreat","clear_view","verify") else None)
                    expected = tracks.update(tick,rows,anchor)
                if frames[frame_index].get("tracks")!=expected:
                    raise ValueError("Visual track divergence")
            frame_index += 1
        if perturbation and not injected and tick == perturbation["tick"] and kind in ("step", "verify", "failure", "mission"):
            sim.inject_disturbance("move_object", perturbation)
            injected = True
        if kind == "step":
            sources = event.get("world", {}).get("sources", {})
            if (event["source"] != "simulation" or sources.get("arm", "simulation") != "simulation"
                    or "device_adapter" in sources.values()):
                raise ValueError("Physical trace cannot be replayed")
            fields = event["command"].copy()
            if version==11:
                rotation = fields.pop("rotation")
            cmd = ActionCommand(**fields)
            if version==11:
                cmd.rotation = rotation
            dt = event["dt"]
            values = (dt, cmd.dx, cmd.dy, cmd.dz, cmd.gripper_cmd, cmd.tilt)
            if (any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
                    or dt <= 0 or type(cmd.push_contact) is not bool or not isinstance(cmd.source, str)):
                raise ValueError(f"Invalid control sample at tick {tick}")
            if active:
                stable = stable+1 if settled(active["goals"], sim, sim.get_observation()) else 0
            if version in (6,7,8,9,10,11) and event.get("pads")!=sim.pad_loads:
                raise ValueError("Pad measurement divergence")
            obs = sim.step(cmd, dt)
            if perturbation:
                positions.append(obs["objects"][perturbation["obj_id"]]["pos"])
            if version in (3,4,5,6,7,8,9,10,11) and "scene" not in event:
                raise ValueError(f"Missing Panda scene at tick {tick}")
            if not injected and "scene" in event and event["scene"] != scene_snapshot(obs):
                raise ValueError(f"3D scene divergence at tick {tick}")
            if not injected and snapshot(obs) != event["state"]:
                raise ValueError(f"Simulation divergence at tick {tick}")
            tick += 1
            for goal, result in pending:
                result["post"].append(verify(goal, evidence(goal, obs)).status)
            pending = [(g, r) for g, r in pending if len(r["post"]) < 10]
        elif kind=="visual_result" and version in (7,8,9,10,11):
            if event is not events[-1] or frame_index!=len(frames):
                raise ValueError("Missing stack observations")
            if version==11:
                visual = audit_vla(sim,check,events,tick)
            elif version==10:
                visual = audit_semantic(sim,check,tick,events)
            elif version==9:
                visual = audit_spatial(sim,check,tick,events)
            else:
                visual = audit_graph(sim,check,tick,events) if version==8 else audit_task(sim,check,tick)
        elif kind == "visual_result" and version in (4,5,6):
            if event is not events[-1] or frame_index!=len(frames):
                raise ValueError("Missing or repeated visual samples")
            idx = check["selection"]
            part = sim.objects[f"body_{idx}"]
            settled_part = (math.dist(part.pos[:2],DEST)<.035 and not part.grasped
                            and abs(part.pos[2]-part.height/2)<.005 and math.hypot(*part.vel)<.025)
            if check["success"]:
                if (not settled_part or len(frames)<5 or check["reason"]!="verified"
                        or frames[-1]["tick"]!=tick or len(frames[0]["objects"])!=count):
                    raise ValueError("Unsupported placement claim")
                initial = frames[0]["objects"]
                points = []
                for view in frames[-3:]:
                    placed = match(view["objects"],initial[idx])
                    for j,neighbor in enumerate(initial):
                        if j!=idx:
                            other = match(view["objects"],neighbor)
                            if not other or math.dist(other["xy"],neighbor["xy"])>.012:
                                raise ValueError("Missing neighbor evidence")
                    if not placed or math.dist(placed["xy"],DEST)>.035:
                        raise ValueError("Missing visual placement evidence")
                    points.append(placed["xy"])
                if any(math.dist(pt,points[0])>.004 for pt in points):
                    raise ValueError("Visual position not stable")
            visual = dict(verified=check["success"],settled=settled_part,frames=frame_index)
        elif kind == "disturbance":
            if not sim.inject_disturbance(event["action"], event["params"])["ok"]:
                raise ValueError(f"Disturbance divergence at tick {tick}")
        elif kind == "stop":
            sim.emergency_stop()
        elif kind == "resume":
            sim.clear_estop()
        elif kind in ("verify", "failure"):
            goal = event["goal"]
            if kind == "verify" and verify(goal, event["sample"]).status != event["status"]:
                raise ValueError(f"Verifier divergence at tick {tick}")
            if not event["final"]:
                continue
            audit = verify(goal, evidence(goal, sim.get_observation())).status
            result = dict(tick=tick, skill=goal["name"], status=event["status"],
                          detail=event["detail"], audit=audit, post=[])
            results.append(result)
            pending.append((goal, result))
        elif kind == "mission":
            if event["detail"] == "START":
                active, stable = event, 0
            elif event["status"] in ("failed", "cancelled", "succeeded"):
                if not active or active["mission_id"] != event["mission_id"]:
                    raise ValueError("Unmatched mission terminal")
                passed = stable >= 9 and settled(active["goals"], sim, sim.get_observation())
                if event["status"] == "succeeded" and not injected and not passed:
                    raise ValueError(f"Mission evidence divergence at tick {tick}")
                missions.append(dict(tick=tick, status=event["status"], stable=passed))
                active = None
        elif kind not in ("revision", "recovery"):
            raise ValueError(f"Unknown event {kind}")
    if tick != data["ticks"]:
        raise ValueError("Missing steps")
    report = {"ticks": tick, "results": results, "metrics": metrics(results)}
    if visual is not None:
        report["visual"] = visual
    if missions:
        report["missions"] = missions
    if perturbation:
        report.update(positions=positions, disturbance=perturbation)
    return report


def metrics(results):
    claims = [r for r in results if r["status"] == "PASS"]
    checked = [r for r in claims if r["audit"] != "UNKNOWN"]
    false = sum(r["audit"] == "FAIL" for r in checked)
    complete = [r for r in results if len(r["post"]) == 10]
    stable = sum(r["audit"] == "PASS" and all(v == "PASS" for v in r["post"]) for r in complete)
    return dict(terminal=len(results), claims=len(claims), audited_claims=len(checked),
                false_successes=false, false_success_rate=false/len(checked) if checked else None,
                unknown=sum(r["status"] == "UNKNOWN" for r in results),
                complete_windows=len(complete), stable=stable,
                sustained_success_rate=stable/len(complete) if complete else None)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=argparse.FileType("r"))
    print(json.dumps(replay(json.load(parser.parse_args().episode)), indent=2, ensure_ascii=False))
