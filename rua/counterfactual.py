"""Run a bounded local controller fork. No live runtime, external models or user programs."""
import math

from .config import RUAConfig
from .episode import replay
from .runtime import RUARuntime
from .verification import evidence, goal_for, verify


def _spec(goal, env):
    # Only copy known physical parameters. Never invoke a custom skill from a trace.
    name, oid = goal["name"], goal["obj_id"]
    if oid not in env.objects or name not in ("push_object", "pick_and_place", "pick_object"):
        raise ValueError("仅支持推动、抓取及分区抓放")
    args = dict(obj_id=oid)
    if name == "pick_and_place":
        if goal["zone_id"] not in env.zones:
            raise ValueError("Unknown zone")
        args["zone_id"] = goal["zone_id"]
    if name == "push_object":
        u, v = goal["dir_xy"]
        distance = goal["distance_m"]
        if (any(type(x) not in (float, int) or not math.isfinite(x) for x in (u, v, distance))
                or not .999 < math.hypot(u, v) < 1.001 or not .04 <= distance <= .30):
            raise ValueError("Unsupported push geometry")
        args.update(direction=[u, v], distance_m=distance)
    return dict(name=name, args=args)


def compare(data, disturbance):
    """Audit a recorded baseline and fixed commands, then fork at a matched control step."""
    if not isinstance(disturbance, dict):
        raise ValueError("缺少扰动参数")
    report = replay(data, perturbation=disturbance)
    tick = disturbance["tick"]
    steps = [e for e in data["events"] if e["kind"] == "step"]
    selected = steps[tick]
    sid = selected.get("skill_id")
    if not sid or tick > 1200:
        raise ValueError("请选择前 1200 步内正在执行的技能")
    finals = {e["goal"]["skill_id"]: e for e in data["events"]
              if e["kind"] in ("verify", "failure") and e.get("final") and e["goal"].get("skill_id")}
    if sid not in finals:
        raise ValueError("请先等待技能结束并重新读取回合")
    terminal = finals[sid]
    goal = terminal["goal"]
    end = terminal["tick"]
    if (not tick <= end < len(steps) - 9 or steps[end].get("skill_id") != sid
            or any(e.get("skill_id") != sid for e in steps[tick:end+1])):
        raise ValueError("需要连续的同一技能和完整的后续 10 步观测")
    if any(e["kind"] in ("stop", "resume", "disturbance") and e["tick"] <= terminal["tick"]
           for e in data["events"]):
        raise ValueError("原任务含暂停或外部扰动，请使用连续基线")
    cfg = RUAConfig()
    cfg.omni.tts_enabled = False
    rt = RUARuntime(cfg, physics="mujoco" if data.get("physics_version") == 3 else "tabletop")
    rt.env.physics_version = data.get("physics_version", 1)
    current = None
    for i, step in enumerate(steps[:tick+1]):
        dt = step["dt"]
        if not .01 <= dt <= .1:
            raise ValueError("Unsupported control period")
        key = step.get("skill_id")
        if key and current != key:
            if rt.agent.is_busy() or key not in finals:
                raise ValueError("不支持抢占或未结束的前置任务")
            intent = finals[key]["goal"]
            if intent["name"] != step["skill"]:
                raise ValueError("Skill mismatch")
            spec = _spec(intent, rt.env)
            if not rt.agent.execute_skill_program([spec])["ok"]:
                raise ValueError("Skill compilation failed")
            current = key
        if i == tick:
            duck = step.get("world", {}).get("devices", {}).get("desktop_robot", {})
            if duck.get("pos", rt.desktop_robot.pos) != rt.desktop_robot.pos:
                raise ValueError("桌面机器人状态不一致")
            break
        rt.step_once(dt)
        actual = rt.episode.events[-1]
        if any(actual[k] != step[k] for k in ("state", "command", "skill", "phase")):
            raise ValueError(f"扰动前轨迹不一致，已在第 {i} 步停止")
        devices = step.get("world", {}).get("devices", {})
        duck = devices.get("desktop_robot", {})
        if any(duck[k] != actual["world"]["devices"]["desktop_robot"].get(k)
               for k in ("pos", "visible", "safety_radius") if k in duck):
            raise ValueError("桌面机器人状态不一致")
    task = rt.agent.active_task
    if not task or task.name != goal["name"]:
        raise ValueError("无法恢复目标技能")
    if goal["name"] == "push_object":
        if math.dist(task.args["_start_obj_pos"], goal["_start_obj_pos"]) > .001:
            raise ValueError("推动起点不一致")
    # Compare the other objects with their pre-intervention positions too.
    initial = {k: list(o.pos) for k, o in rt.env.objects.items()
               if k not in {goal["obj_id"], disturbance["obj_id"]}}
    if not rt.inject_disturbance("move_object", disturbance)["ok"]:
        raise ValueError("扰动注入失败")
    # Use only the pre-fork state and the task intent. No future commands.
    limit = min(900, math.ceil(20 / dt))
    for _ in range(limit):
        rt.step_once(dt)
        if not rt.agent.is_busy():
            break
    else:
        rt.episode.failure(goal_for(task), "CLOSED_LOOP_TIMEOUT")
        rt.agent.suspend_active("CLOSED_LOOP_TIMEOUT", estop=True)
    for _ in range(10):
        rt.step_once(dt)
    branch = rt.episode.export()
    branch["physics_version"] = rt.env.physics_version
    audited = replay(branch)
    outcome = audited["results"][-1]
    stable = (outcome["status"] == outcome["audit"] == "PASS" and outcome["post"] == ["PASS"]*10
              and verify(goal, evidence(goal, rt.world.observation)).status == "PASS")
    fixed = next(r for r in report["branch"]["results"] if r["tick"] == end)
    displacements = {k: round(1000*math.dist(p, rt.env.objects[k].pos), 1) for k, p in initial.items()}
    report["closed_loop"] = dict(
        episode=branch, fork_tick=tick, original_end=terminal["tick"], outcome=outcome, stable=stable,
        other_displacement_mm=displacements,
        fixed_stable=fixed["audit"] == "PASS" and fixed["post"] == ["PASS"]*10,
        recoveries=[e for e in branch["events"] if e["kind"] == "recovery" and e["tick"] >= tick])
    return report
