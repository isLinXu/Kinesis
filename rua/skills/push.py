from ..embodiment import ActionCommand
from ..verification import push_errors
import math


def push_object(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    oid = task.args.get("obj_id")
    obj = agent._get_tracked_obj(oid)
    if obj is None:
        task.failure_reason = "PUSH_TARGET_UNKNOWN"
        return "failed"
    vx, vy = float(task.args["dir_xy"][0]), float(task.args["dir_xy"][1])
    dist_m = float(task.args.get("distance_m", 0.12))
    if obs["robot"].get("state_source", "simulation") != "simulation":
        task.failure_reason = "PUSH_REQUIRES_CALIBRATED_FEEDBACK"
        return "failed"
    # Preserve the requested endpoint. Withdraw while the tracker rejects a jump.
    start_p = task.args["_start_obj_pos"]
    measured = obs.get("sim_objects", {}).get(oid, {}).get("pos", obj.pos)
    if task.phase == "init" and math.dist(start_p[:2], measured[:2]) <= .015:
        start_p = task.args["_start_obj_pos"] = list(measured)
    origin = task.args.get("_push_origin", start_p)
    goal = [start_p[0] + vx * dist_m, start_p[1] + vy * dist_m]
    if not obj.visible or obj.missing_ticks or obj.outlier_streak:
        task.args["_lost_ticks"] = task.args.get("_lost_ticks", 0) + 1
        if task.args["_lost_ticks"] > 12:
            task.failure_reason = "PUSH_OBSERVATION_LOST"
            return "failed"
        task.args["_push_contact"] = False
        task.target_ee = [ee[0], ee[1], max(ee[2], .24)]
        task.target_gripper = 1.
        return "running"

    waiting = task.args.pop("_lost_ticks", 0)
    vx, vy = task.args.get("_approach_dir", (vx, vy))
    dx, dy = measured[0]-origin[0], measured[1]-origin[1]
    shifted = (math.hypot(dx, dy) > .025 if task.phase != "push_sweep"
               else abs(dx*vy-dy*vx) > .015 or dx*vx+dy*vy < -.02)
    if task.phase != "push_retreat" and (waiting or shifted):
        attempts = task.args.get("_replans", 0)
        if attempts >= 2:
            task.failure_reason = "PUSH_REPLAN_LIMIT"
            return "failed"
        remaining = math.dist(goal, measured[:2])
        if remaining > .38:
            task.failure_reason = "PUSH_GOAL_OUT_OF_REACH"
            return "failed"
        task.args.update(_push_contact=False, _replans=attempts+1)
        agent.on_recovery(task, "PUSH_RELOCALIZED", attempts+1)
        agent.verification_stats["recoveries"] += 1
        task.phase_timer = 0.
        if remaining < .015:
            task.phase = "push_retreat"
        else:
            origin = task.args["_push_origin"] = list(measured)
            vx, vy = task.args["_approach_dir"] = [(goal[i]-origin[i])/remaining for i in range(2)]
            task.phase = "push_retract"
    if task.phase == "push_retract":
        if task.phase_timer > 2:
            task.failure_reason = "PUSH_RETRACT_TIMEOUT"
            return "failed"
        task.target_ee = [ee[0], ee[1], .24]
        task.target_gripper = 1.
        if ee[2] >= .23:
            task.phase = "push_above"
            task.phase_timer = 0.
        return "running"

    behind_x = origin[0] - vx * (obj.radius + .085)
    behind_y = origin[1] - vy * (obj.radius + .085)
    if abs(behind_x) > .52 or abs(behind_y) > .32:
        task.failure_reason = "PUSH_APPROACH_OUT_OF_BOUNDS"
        return "failed"
    # In the tabletop simulator the hand touches before its center reaches
    # the object. Leave room for sliding after the last contact impulse.
    offset = obj.radius + agent.env.PUSH_RADIUS + .012
    end_x = goal[0] - vx * offset
    end_y = goal[1] - vy * offset
    push_z = max(0.068, min(0.105, obj.pos[2] + obj.height * 0.45))

    if task.phase == "init":
        task.phase = "push_above"
        task.phase_timer = 0.0
    if task.phase in ("push_above", "push_descend") and agent._is_point_blocked_by_obstacle([behind_x, behind_y, push_z], obs):
        task.failure_reason = "PUSH_APPROACH_BLOCKED"
        return "failed"
    if task.phase_timer > 4.0:
        task.failure_reason = "PUSH_TIMEOUT:" + task.phase
        return "failed"
    if task.phase == "push_above":
        task.args["_push_contact"] = False
        task.target_ee = [behind_x, behind_y, 0.24]
        task.target_gripper = 0.0
        task.target_tilt = 0.0
        if agent._dist3(ee, task.target_ee) < .004:
            task.phase = "push_descend"
            task.phase_timer = 0.0
    elif task.phase == "push_descend":
        task.args["_push_contact"] = False
        task.target_ee = [behind_x, behind_y, push_z]
        task.target_gripper = 0.0
        if agent._dist3(ee, task.target_ee) < .002:
            task.phase = "push_sweep"
            task.phase_timer = 0.0
    elif task.phase == "push_sweep":
        task.args["_push_contact"] = True
        task.target_ee = [end_x, end_y, push_z]
        task.target_gripper = 0.0
        task.speed_scale = 0.72
        rx, ry = goal[0]-obj.pos[0], goal[1]-obj.pos[1]
        err, lateral = -(rx*vx+ry*vy), abs(rx*vy-ry*vx)
        # For a new approach direction, avoid delivering a contact impulse to a bystander.
        # The hand still decelerates during retreat, but contact is disabled immediately.
        blocked = False
        if task.args.get("_replans"):
            trial = command(task, obs, dt)
            alpha = min(1., dt * agent.env.VELOCITY_RESPONSE)
            next_xy = [ee[i] + (1-alpha)*obs["robot"]["ee_vel"][i]*dt + alpha*delta
                       for i, delta in enumerate((trial.dx, trial.dy))]
            blocked = any(
                other != oid and math.dist(next_xy, state["pos"][:2]) <= state["radius"] + agent.env.PUSH_RADIUS + .0003
                for other, state in obs.get("sim_objects", {}).items()
            )
        if blocked or math.hypot(ee[0]-end_x, ee[1]-end_y) < .002 or err >= -.012 or lateral > .015:
            task.args["_push_contact"] = False
            task.phase = "push_retreat"
            task.phase_timer = 0.0
    elif task.phase == "push_retreat":
        task.args["_push_contact"] = False
        task.target_ee = [ee[0], ee[1], 0.26]
        task.target_gripper = 1.0
        if ee[2] >= .23:
            return "done"
    return "running"


def recover(agent, task, sample, detail):
    err, lateral = push_errors(task.args, sample["obj"]["pos"])
    if task.verify_attempts or err >= -.02 or lateral > .015 or sample["held"]:
        return False
    # Retain the original endpoint and re-approach behind the current object.
    task.phase = "push_above"
    task.args["_push_origin"] = list(sample["obj"]["pos"])
    return True


def command(task, f_obs, dt):
    # Precision line tracking in simulation. Avoid lateral CEM sampling
    # noise at the contact point; retain the final obstacle barrier.
    delta = [x-y for x, y in zip(task.target_ee, f_obs["robot"]["ee_pos"])]
    contact = task.args.get("_push_contact", False)
    speed = .12 if contact else .34
    gain = min(.4, dt*speed/max(math.hypot(*delta), 1e-6))
    cmd = ActionCommand(*(gain*x for x in delta), source="push_servo",
                        gripper_cmd=1., push_contact=contact)
    return cmd
