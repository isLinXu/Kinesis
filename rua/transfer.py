"""Read-only transfer diagnostics. No deployment, driver construction or action dispatch."""
import math

from .episode import replay
from .embodiment import SimTabletopAdapter
from .mission import plan
from .real_robots import FrankaUDPBridgeAdapter, SafetyFenceConfig


def in_bounds(point, fence):
    return len(point) == 3 and all(lo <= p <= hi for p, (lo, hi) in
                                     zip(point, (fence.x_bounds, fence.y_bounds, fence.z_bounds)))


def retime_tcp(events, fence):
    """Subdivide a verified TCP polyline. Only return offline measurements, never deploy it."""
    start = SimTabletopAdapter().get_observation()["robot"]["ee_pos"]
    original = duration = peak_speed = peak_step = max_error = 0.
    total = 0
    for event in events:
        if event["kind"] != "step":
            continue
        dt = event["dt"]
        if not .01 <= dt <= .1:
            return {"status": "unsupported_period"}
        end = event["state"]["ee"]
        budget = min(fence.max_step_m, dt*fence.max_speed_mps)
        # Leave room for rounding absolute waypoints to the bridge's 5-decimal wire grid.
        if budget <= .00002:
            return {"status": "insufficient_resolution"}
        n = max(1, math.ceil(math.dist(start, end)/(budget-.00002)))
        if total+n > 100000:
            return {"status": "budget_exceeded"}
        point = start
        for j in range(1, n+1):
            target = [round(a+(b-a)*j/n, 5) for a, b in zip(start, end)]
            step = math.dist(point, target)
            if step > budget+1e-9 or not in_bounds(target, fence):
                return {"status": "outside_envelope", "tick": event["tick"]}
            peak_step = max(peak_step, step)
            peak_speed = max(peak_speed, step/dt)
            point = target
        max_error = max(max_error, math.dist(end, point))
        start = point
        total += n
        original += dt
        duration += n*dt
    return dict(status="offline_only", steps=total, original_s=round(original, 4),
                duration_s=round(duration, 4), peak_mps=round(peak_speed, 6),
                peak_step_m=round(peak_step, 6), max_waypoint_error_mm=round(max_error*1000, 5))


def audit(data, fence=None):
    """Check an exact simulated trace against the configured Cartesian driver envelope."""
    fence = fence or SafetyFenceConfig()
    baseline = replay(data)
    violations = {}
    peak = 0.

    def flag(code, tick):
        row = violations.setdefault(code, dict(first_tick=tick, count=0))
        row["count"] += 1

    for e in data["events"]:
        if e["kind"] != "step":
            continue
        cmd, state, dt = e["command"], e["state"], e["dt"]
        distance = math.hypot(*(cmd.get(k, 0.) for k in ("dx", "dy", "dz")))
        peak = max(peak, distance/dt)
        if distance > min(fence.max_step_m, fence.max_speed_mps*dt)+1e-9:
            flag("would_clamp", e["tick"])
        if not in_bounds(state["ee"], fence):
            flag("workspace", e["tick"])
        if cmd.get("push_contact"):
            flag("simulation_contact", e["tick"])
        if state["estop"]:
            flag("stop", e["tick"])
    for r in baseline["results"]:
        if r["status"] != "PASS" or r["audit"] != "PASS":
            flag("unverified_skill", r["tick"])
    return dict(steps=baseline["ticks"], metrics=baseline["metrics"], missions=baseline.get("missions", []),
                violations=violations, tcp_timing=retime_tcp(data["events"], fence),
                peak_command_mps=round(peak, 5), speed_limit_mps=fence.max_speed_mps,
                step_limit_m=fence.max_step_m, motion_authorized=False)


def assessment(rt, world, rules=None):
    """Recommend a next step from camera observations only. A marker verifies XY, never grasp."""
    driver = rt.hardware.driver
    bridge = isinstance(driver, FrankaUDPBridgeAdapter)
    peer = driver.peer_kind if bridge else "no_bridge"
    table = world.vision["table"]
    blockers = []
    if peer != "physical_declared":
        blockers.append("nonphysical_or_unknown_peer")
    if not bridge or not driver.table_frame or not driver.session:
        blockers.append("no_table_session")
    if world.sources["arm"] != "franka_feedback":
        blockers.append("no_fresh_arm_feedback")
    if rt.agent.motion_blocked or rt.hardware.fault:
        blockers.append("hold")
    if not in_bounds(world.observation["robot"]["ee_pos"], rt.hardware.safety):
        blockers.append("tcp_out_of_bounds")
    if table.get("mode") not in ("opencv", "realsense"):
        blockers.append("no_backend_camera")
    if not table["fresh"] or not table["objects"]:
        blockers.append("no_stable_markers")
    if (table.get("arm_source") != "franka_feedback" or table.get("seq") is None
            or table["seq"] > world.sequence):
        blockers.append("unpaired_feedback")
    if not table.get("calibration") or table["calibration"]["origin"] != "captured":
        blockers.append("no_camera_profile")
    positions = table["objects"]
    proposed = None
    if rules:
        proposed = plan(rules, rt.env, positions, margin=.01)
        if proposed["status"] == "unknown":
            blockers.append("missing_goal_markers")
    else:
        blockers.append("no_goals")
    offsets = {oid: round(1000*math.dist(xy, world.observation["objects"][oid]["pos"][:2]), 2)
               for oid, xy in positions.items() if oid in world.observation["objects"]}
    if any(v > 25 for v in offsets.values()):
        blockers.append("scene_divergence")
    return dict(physics=rt.physics, contacts=world.observation["robot"].get("contacts", {}),
                lift_thresholds=getattr(rt.env,"lift_thresholds",{}), peer=peer, arm=world.sources["arm"], fault=rt.hardware.fault,
                observation=rt.observation_report(), camera_id=rt.cameras.device_id("exo"),
                mode="shadow", reference_guard=rt.reference_guard, motion_authorized=False, blockers=blockers, table=table,
                twin_error_mm=offsets, visual_plan=proposed, sequence=world.sequence)


def rehearse(table, payload, fence, physics="tabletop", lift_thresholds=None):
    """Seed an isolated simulation from one stable scene. Never reuse a live controller."""
    from .config import RUAConfig
    from .runtime import RUARuntime
    from .table_vision import TAGS

    xy = table["objects"]
    if not table["fresh"] or set(xy) != set(TAGS.values()):
        raise ValueError("All five object markers must be stable in the same capture")
    cfg = RUAConfig()
    cfg.omni.tts_enabled = False
    sim = RUARuntime(cfg, physics=physics)
    if physics == "mujoco":
        sim.env.lift_thresholds = dict(lift_thresholds or {})
    for oid, (x, y) in xy.items():
        if abs(x) > .47 or abs(y) > .27:
            raise ValueError("Marker outside simulator workspace")
        for other, p in xy.items():
            if other != oid and math.dist([x, y], p) < sim.env.objects[oid].radius + sim.env.objects[other].radius:
                raise ValueError("Overlapping object footprints")
        sim.inject_disturbance("move_object", dict(obj_id=oid, x=x, y=y))
    sim.mission.start(sim, payload)
    for _ in range(1600):
        sim.step_once()
        if sim.mission.status != "running":
            break
    else:
        sim.mission.cancel(sim, "REHEARSAL_TIMEOUT")
    data = sim.episode.export()
    return dict(mode="isolated_simulation", input_frame=table, mission=sim.mission.snapshot(),
                audit=audit(data, fence), episode=data, motion_authorized=False)
