"""Pose, release, inspection and waypoint skills."""


def safe_setdown(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    held = obs["robot"].get("held_object")
    grip = obs["robot"]["gripper"]
    objs = agent._all_tracked_objects()
    oid = task.args.get("obj_id") or held
    obj = objs.get(oid) if oid else None
    safe_z = (obj.height * 0.5 + 0.025) if obj else 0.075
    if task.phase == "init":
        task.phase = "lower"
        task.phase_timer = 0.0
        task.target_ee = [ee[0], ee[1], safe_z]
        task.target_gripper = 0.0
    elif task.phase == "lower":
        task.target_ee = [task.target_ee[0], task.target_ee[1], safe_z]
        task.target_gripper = 0.0
        if ee[2] <= safe_z + 0.028 or task.phase_timer > 2.4:
            task.phase = "open"
            task.phase_timer = 0.0
            task.target_gripper = 1.0
    elif task.phase == "open":
        task.target_ee = [ee[0], ee[1], ee[2]]
        task.target_gripper = 1.0
        if (held is None and grip > 0.72) or task.phase_timer > 0.65:
            task.phase = "lift_clear"
            task.phase_timer = 0.0
            task.target_ee = [ee[0], ee[1], 0.28]
    elif task.phase == "lift_clear":
        task.target_gripper = 1.0
        if ee[2] >= 0.24 or task.phase_timer > 1.2:
            return "done"
    return "running"


def move_home(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    held = obs["robot"].get("held_object")
    task.phase = "transit_home"
    task.target_ee = [0.0, -0.02, 0.30]
    task.target_gripper = 1.0 if held is None else 0.0
    task.target_tilt = 0.0
    return "done" if agent._dist3(ee, task.target_ee) < 0.022 else "running"


def release_gripper(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    grip = obs["robot"]["gripper"]
    task.phase = "open"
    task.target_ee = list(ee)
    task.target_gripper = 1.0
    return "done" if grip > 0.82 else "running"


def move_to_pose(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    held = obs["robot"].get("held_object")
    task.phase = "move_pose"
    task.args["_push_contact"] = False
    task.target_ee = list(task.args["pos"])
    task.target_tilt = float(task.args.get("tilt", 0.0) or 0.0)
    g_ov = task.args.get("gripper")
    task.target_gripper = float(g_ov) if g_ov is not None else (0.0 if held is not None else 1.0)
    task.speed_scale = float(task.args.get("speed", 0.90) or 0.90)
    if agent._dist3(ee, task.target_ee) < 0.024 or task.phase_timer > 3.4:
        return "done"
    return "running"


def execute_trajectory(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    held = obs["robot"].get("held_object")
    wps = task.args.get("waypoints") or []
    if not wps:
        return "done"
    idx = int(task.args.get("_wp_idx", 0))
    if idx >= len(wps):
        reps_done = int(task.args.get("_rep_done", 0)) + 1
        reps_tot = int(task.args.get("repeat", 1))
        if reps_done < reps_tot:
            task.args["_rep_done"] = reps_done
            task.args["_wp_idx"] = 0
            idx = 0
        else:
            task.args["_push_contact"] = False
            return "done"
    wp = wps[idx]
    task.phase = f"traj_{idx + 1}/{len(wps)}"
    task.target_ee = list(wp["pos"])
    task.target_tilt = float(wp.get("tilt", 0.0))
    g_ov = wp.get("gripper")
    task.target_gripper = float(g_ov) if g_ov is not None else (0.0 if held is not None else 1.0)
    task.speed_scale = float(wp.get("speed", 0.92))
    task.args["_push_contact"] = bool(wp.get("push_contact", False))
    dist = agent._dist3(ee, task.target_ee)
    if dist < 0.028:
        hold_t = float(task.args.get("_hold_t", 0.0)) + dt
        task.args["_hold_t"] = hold_t
        if hold_t >= float(wp.get("hold_s", 0.05)):
            task.args["_wp_idx"] = idx + 1
            task.args["_hold_t"] = 0.0
            task.phase_timer = 0.0
    elif task.phase_timer > 3.2:
        task.args["_missed_waypoint"] = True
        task.args["_wp_idx"] = idx + 1
        task.args["_hold_t"] = 0.0
        task.phase_timer = 0.0
    return "running"


def inspect_object(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    held = obs["robot"].get("held_object")
    oid = task.args["obj_id"]
    obj = agent._get_tracked_obj(oid)
    if obj is None:
        task.failure_reason = "TARGET_OBJECT_UNKNOWN"
        return "failed"
    agent.memory.note_reference(obj_id=oid, task_summary=task.description)
    if task.phase == "init":
        task.phase = "hover_inspect"
        task.phase_timer = 0.0
    if task.phase == "hover_inspect":
        task.target_ee = [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.5 + 0.14]
        task.target_gripper = 1.0 if held is None else 0.0
        if agent._dist3(ee, task.target_ee) < 0.028 and task.phase_timer > 0.9:
            frag = "易碎品（需低速轻抓）" if obj.fragile else "非易碎品"
            agent.emit_voice(
                f"巡检完成：{obj.name_zh}，{frag}，质量 {obj.mass:.2f} 千克，位于 ({obj.pos[0]:.2f}, {obj.pos[1]:.2f})。",
                "INSPECT",
            )
            return "done"
    return "running"
