"""Shared grasp, transport, placement, pouring and eviction phases."""
import math


def manipulate(agent, task, obs, dt):
    ee = obs["robot"]["ee_pos"]
    held = obs["robot"].get("held_object")
    grip = obs["robot"]["gripper"]
    objs = agent._all_tracked_objects()
    # --- PICK OBJECT / PICK AND PLACE / EVICT / STACK / POUR ---
    oid = task.args.get("obj_id") or task.args.get("src_obj_id") or task.args.get("_resolved_obj_id")
    if task.name == "place_held":
        if not oid:
            oid = held
            if oid:
                task.args["_resolved_obj_id"] = oid
        if not oid:
            task.failure_reason = "NO_OBJECT_HELD"
            agent.emit_voice("当前夹爪为空，无法执行放置。", "STATUS")
            return "failed"
        if task.phase == "init":
            task.phase = "transit" if held == oid else "approach_above"
            task.phase_timer = 0.0

    obj = agent._get_tracked_obj(oid)
    if obj is None:
        task.failure_reason = "TARGET_OBJECT_UNKNOWN"
        return "failed"

    if task.phase in ("lift", "transit", "descend_place") and held != oid:
        if task.retries >= task.max_retries:
            task.failure_reason = "REGRASP_LIMIT"
            return "failed"
        task.retries += 1
        agent.on_recovery(task, "GRIP_LOST", task.retries)
        agent.verification_stats["recoveries"] += 1
        task.phase = "approach_above"
        task.phase_timer = 0.
        task.target_ee = [ee[0], ee[1], max(.29, ee[2])]
        task.target_gripper = 1.
        return "running"

    # If target object has never been seen yet in this episode (e.g. tick-0 occlusion), wait briefly for first lock!
    if obj.seen_count == 0 and held != oid:
        task.target_ee = [ee[0], ee[1], max(0.30, ee[2])]
        task.target_gripper = 1.0
        if task.phase_timer > 1.2:
            # Proceed using catalog fallback if occluded longer than 1.2s
            obj.seen_count = 1
        else:
            return "running"

    # P1-A: Crowded-Zone Auto-Eviction Preemption!
    # Before picking target object for pick_and_place, verify target zone has a collision-free slot.
    if (
        task.name == "pick_and_place"
        and task.phase == "init"
        and held != oid
        and int(task.args.get("_evictions_done", 0)) < 2
    ):
        zid = task.args["zone_id"]
        _, is_free, best_gap = agent._find_free_place_slot(zid, oid, margin_extra=0.015)
        if not is_free:
            evict_oid = agent._choose_eviction_occupant(zid, oid)
            if evict_oid is not None:
                stage_pos = agent._find_free_table_spot(evict_oid, zid, agent.env.zones[zid].center)
                evict_task = agent._make_skill(
                    "evict_from_zone",
                    {"obj_id": evict_oid, "from_zone_id": zid, "stage_pos": stage_pos},
                    grounding_note=f"crowded_zone_evict(gap={best_gap:.3f}m)",
                )
                if evict_task is not None:
                    agent._hydrate_arm_task_priors(evict_task)
                    task.args["_evictions_done"] = int(task.args.get("_evictions_done", 0)) + 1
                    agent.task_queue.appendleft(task)
                    agent.active_task = evict_task
                    agent.active_task.last_progress_ee = list(agent.env.ee_pos)
                    agent._perception_stats["zone_evictions"] += 1
                    agent._log_slow(
                        "CROWD-EVICT",
                        f"目标区「{agent.env.zones[zid].name_zh}」拥挤 (max_gap={best_gap:.3f}m)，先腾挪「{objs[evict_oid].name_zh}」至安全空位",
                    )
                    agent.memory.record_event("skill", f"满区腾挪：{evict_task.description}", agent.env.sim_time)
                    return "evicted_preempt"

    duck_active = agent._get_microduck_obstacle() is not None
    has_sphere_obs = agent._obs_track.active
    safe_hover_z = min(0.45, max(0.34 if has_sphere_obs else (0.31 if duck_active else 0.26), 0.30 + task.carry_z_bonus))

    # Yield-Obstacle Phase: pre-position safely HIGH directly above the target and wait for obstacle/Microduck to clear!
    if task.phase == "yield_obstacle":
        task.yield_timer += dt
        # Bidirectional multi-embodiment coordination: if an idle Microduck is parked on top of the
        # manipulation point, politely command it to step aside instead of aborting!
        duck = agent.desktop_robot
        duck_ob = agent._get_microduck_obstacle()
        if (
            duck is not None
            and duck_ob is not None
            and getattr(duck, "active_behavior", "idle") in ("idle", "look_at", "nod", "curious", "greet", "quack", "crouch")
        ):
            chk0 = list(task.args.get("_yield_check_pt", [obj.pos[0], obj.pos[1], 0.08]))
            if math.hypot(chk0[0] - duck_ob["pos"][0], chk0[1] - duck_ob["pos"][1]) < 0.165:
                bx_lo, bx_hi = duck.safety.x_bounds
                by_lo, by_hi = duck.safety.y_bounds
                escape_spot = None
                for cand_x in (-0.42, -0.34, 0.0, 0.34, 0.42):
                    for cand_y in (-0.16, 0.21, -0.02, 0.14):
                        cx_c = max(bx_lo, min(bx_hi, cand_x))
                        cy_c = max(by_lo, min(by_hi, cand_y))
                        if math.hypot(cx_c - chk0[0], cy_c - chk0[1]) >= 0.23 and math.hypot(cx_c, cy_c + 0.34) >= 0.21:
                            escape_spot = [cx_c, cy_c]
                            break
                    if escape_spot is not None:
                        break
                if escape_spot is not None:
                    duck.apply_command({"action": "walk_to", "target_pos": escape_spot})
                    agent._log_slow("MULTI-YIELD", f"协调桌面小黄鸭主动避让至 ({escape_spot[0]:.2f}, {escape_spot[1]:.2f})")

        ret_phase = str(task.args.get("_yield_return_phase", "descend_grasp"))
        if ret_phase in ("approach_above", "descend_grasp"):
            check_pt = [obj.pos[0], obj.pos[1], max(0.05, obj.pos[2] + obj.height * 0.14 + task.grasp_z_offset)]
            task.args["_yield_check_pt"] = list(check_pt)
        else:
            check_pt = list(task.args.get("_yield_check_pt", [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.14]))
        hover_z = max(0.36 if has_sphere_obs else 0.30, safe_hover_z)
        # Pre-position overhead at safe altitude (above Microduck 0.25m & obstacle) so descent is instant once clear!
        task.target_ee = [check_pt[0], check_pt[1], min(0.45, hover_z)]
        task.target_gripper = 0.0 if held == oid else 1.0
        if not agent._is_point_blocked_by_obstacle(check_pt, obs, margin=0.042):
            task.phase = ret_phase
            task.phase_timer = 0.0
            task.yield_timer = 0.0
            agent._log_slow("SAFETY-RESUME", f"障碍物/协同设备已让开，恢复阶段 {ret_phase}（「{obj.name_zh}」）")
            return "running"
        if task.yield_timer > 4.0:
            task.failure_reason = "TARGET_BLOCKED_BY_OBSTACLE"
            return "failed"
        return "running"

    if task.phase == "init":
        task.args["_grasp_anchor_pos"] = list(obj.pos)
        task.args["_spiral_idx"] = 0
        if held == oid:
            if hasattr(agent.env, "ready_to_lift") and not agent.env.ready_to_lift(oid):
                if task.phase_timer > 1.2:
                    task.failure_reason = "INSUFFICIENT_GRIP"
                    return "failed"
                return "running"
            task.phase = "lift"
        else:
            task.phase = "approach_above"
        task.phase_timer = 0.0

    # Tactile micro-spiral search offsets when retrying missed grasps under systematic sensor bias
    _SPIRAL_OFFSETS = [
        (0.0, 0.0),
        (0.0, 0.0),
        (0.034, 0.0),
        (-0.034, 0.0),
        (0.0, 0.034),
        (0.0, -0.034),
        (0.026, 0.026),
    ]
    sp_idx = min(len(_SPIRAL_OFFSETS) - 1, int(task.args.get("_spiral_idx", 0)))
    sp_ox, sp_oy = _SPIRAL_OFFSETS[sp_idx]
    grasp_pt = [
        max(-0.48, min(0.48, obj.pos[0] + sp_ox)),
        max(-0.28, min(0.28, obj.pos[1] + sp_oy)),
        max(0.05, obj.pos[2] + obj.height * 0.14 + task.grasp_z_offset),
    ]

    # Do not descend into a stale grasp point while the outlier gate reacquires a moved object.
    if (task.phase in ("approach_above", "descend_grasp", "close_grip") and held is None
            and obs["robot"].get("state_source") == "simulation"):
        if obj.outlier_streak or obj.missing_ticks:
            task.args["_unseen"] = task.args.get("_unseen", 0)+1
            if task.args["_unseen"] > 12:
                task.failure_reason = "GRASP_OBSERVATION_LOST"
                return "failed"
            task.target_ee = [ee[0], ee[1], max(.29, ee[2])]
            task.target_gripper = 1.
            return "running"
        if task.args.pop("_unseen", 0):
            if task.retries >= task.max_retries:
                task.failure_reason = "REGRASP_LIMIT"
                return "failed"
            task.retries += 1
            agent.on_recovery(task, "GRASP_RELOCALIZED", task.retries)
            task.phase = "approach_above"
            task.phase_timer = 0.
            task.args["_grasp_anchor_pos"] = list(obj.pos)
            agent.verification_stats["recoveries"] += 1

    # Pre-grasp obstacle/Microduck safety yield: allow high-altitude approach_above to pre-position overhead,
    # and yield strictly before descending into a blocked grasp point!
    if task.phase in ("descend_grasp", "close_grip") and held != oid:
        if agent._is_point_blocked_by_obstacle(grasp_pt, obs, margin=0.048):
            agent.safety_gate_stats["interventions"] += 1
            agent.safety_gate_stats["yields"] += 1
            agent.safety_gate_stats["last_verdict"] = "BLOCKED"
            agent.safety_gate_stats["last_risk"] = 0.95
            agent.safety_gate_stats["last_note"] = f"目标「{obj.name_zh}」被障碍物/小黄鸭占据，悬停让行"
            task.args["_yield_return_phase"] = "descend_grasp"
            task.args["_yield_check_pt"] = list(grasp_pt)
            task.phase = "yield_obstacle"
            task.phase_timer = 0.0
            task.yield_timer = 0.0
            agent._log_slow("SAFETY-YIELD", f"安全门控：目标「{obj.name_zh}」上方存在障碍物/协同机器人，抬高悬停让行")
            agent.memory.record_event("safety_gate", f"目标「{obj.name_zh}」被障碍物封堵，悬停让行", agent.env.sim_time)
            return "running"

    if task.phase == "approach_above":
        above_z = max(0.36 if has_sphere_obs else (0.29 if duck_active else 0.21), obj.pos[2] + obj.height * 0.5 + 0.12)
        task.target_ee = [grasp_pt[0], grasp_pt[1], above_z]
        task.target_gripper = 1.0
        task.target_tilt = 0.0
        d_xy_ab = math.hypot(ee[0] - task.target_ee[0], ee[1] - task.target_ee[1])
        if (d_xy_ab < 0.028 and abs(ee[2] - above_z) < 0.048) or task.phase_timer > 2.4:
            task.phase = "descend_grasp"
            task.phase_timer = 0.0

    elif task.phase == "descend_grasp":
        task.target_ee = grasp_pt
        task.target_gripper = 1.0
        if agent._dist3(ee, task.target_ee) < 0.022 or task.phase_timer > 2.6:
            task.phase = "close_grip"
            task.phase_timer = 0.0

    elif task.phase == "close_grip":
        task.target_ee = grasp_pt
        task.target_gripper = 0.0
        if held == oid:
            if hasattr(agent.env, "ready_to_lift") and not agent.env.ready_to_lift(oid):
                if task.phase_timer > 1.2:
                    task.failure_reason = "INSUFFICIENT_GRIP"
                    return "failed"
                return "running"
            task.phase = "lift"
            task.phase_timer = 0.0
            task.args["_spiral_idx"] = 0
            agent._log_fast("GRASP-OK", f"触觉力反馈确认抓牢「{obj.name_zh}」", 4.0)
        elif held is not None and held != oid:
            if task.retries >= task.max_retries:
                task.failure_reason = "WRONG_GRASP_LIMIT"
                return "failed"
            agent.on_recovery(task, "WRONG_GRASP", task.retries + 1)
            # Wrong object grasped under severe noise/misdetection -> safely release & retry on tracked pose
            task.target_gripper = 1.0
            task.phase = "approach_above"
            task.phase_timer = 0.0
            task.retries += 1
            agent._log_slow("REFLECT-WRONG-GRASP", f"触觉校验抓偏至 {held}，立即释放重抓「{obj.name_zh}」")
        elif (grip < 0.16 and task.phase_timer > 0.35) or task.phase_timer > 1.1:
            # Strict grasp verification + tactile spiral micro-search recovery!
            if task.retries < max(task.max_retries, 6):
                task.retries += 1
                task.args["_spiral_idx"] = int(task.args.get("_spiral_idx", 0)) + 1
                task.grasp_z_offset = max(-0.020, task.grasp_z_offset - 0.004)
                task.phase = "approach_above"
                task.phase_timer = 0.0
                agent.verification_stats["recoveries"] += 1
                agent.on_recovery(task, "GRASP_SEARCH", task.retries)
                agent._log_slow("REFLECT-RETRY", f"抓取校验未闭合到「{obj.name_zh}」，螺旋触觉微调重试 #{task.retries}")
            else:
                task.failure_reason = "GRASP_VERIFICATION_FAILED"
                return "failed"

    elif task.phase == "lift":
        base_carry_z = 0.37 if has_sphere_obs else (0.29 if duck_active else 0.24)
        carry_z = min(0.45, base_carry_z + task.carry_z_bonus)
        task.target_ee = [obj.pos[0], obj.pos[1], carry_z]
        task.target_gripper = 0.0
        if ee[2] >= carry_z - 0.036 or task.phase_timer > 1.8:
            if task.name == "pick_object":
                return "done"
            task.phase = "transit" if task.name != "pour_into" else "pour_move"
            task.phase_timer = 0.0

    elif task.phase == "transit":
        base_carry_z = 0.37 if has_sphere_obs else (0.29 if duck_active else 0.24)
        carry_z = min(0.45, base_carry_z + task.carry_z_bonus)
        if task.name == "evict_from_zone":
            sp = task.args["stage_pos"]
            # If Microduck walked onto staging spot, dynamically pick another clear staging spot!
            if agent._is_point_blocked_by_obstacle([sp[0], sp[1], 0.08], obs, margin=0.04):
                sp = agent._find_free_table_spot(oid, task.args["from_zone_id"], ee)
                task.args["stage_pos"] = sp
            task.target_ee = [sp[0], sp[1], carry_z]
        elif task.name in ("pick_and_place", "place_held"):
            slot = agent._place_slot(task.args["zone_id"], oid)
            task.args["_chosen_slot"] = slot
            task.target_ee = [slot[0], slot[1], carry_z]
        elif task.name == "place_at_pos":
            tp = task.args["pos"]
            task.target_ee = [float(tp[0]), float(tp[1]), carry_z]
        elif task.name == "stack_object":
            tgt = agent._get_tracked_obj(task.args["target_obj_id"])
            if tgt is None:
                task.failure_reason = "STACK_TARGET_UNKNOWN"
                return "failed"
            task.target_ee = [tgt.pos[0], tgt.pos[1], max(carry_z, tgt.pos[2] + tgt.height + 0.12)]
        task.target_gripper = 0.0
        if math.hypot(ee[0] - task.target_ee[0], ee[1] - task.target_ee[1]) < 0.028 or task.phase_timer > 4.2:
            task.phase = "descend_place"
            task.phase_timer = 0.0

    elif task.phase == "descend_place":
        if task.name == "evict_from_zone":
            sp = task.args["stage_pos"]
            drop_z = obj.height * 0.5 + 0.02
            place_pt = [sp[0], sp[1], drop_z]
        elif task.name in ("pick_and_place", "place_held"):
            slot = agent._place_slot(task.args["zone_id"], oid)
            drop_z = obj.height * 0.5 + 0.02
            place_pt = [slot[0], slot[1], drop_z]
        elif task.name == "place_at_pos":
            tp = task.args["pos"]
            drop_z = obj.height * 0.5 + 0.02
            place_pt = [float(tp[0]), float(tp[1]), drop_z]
        elif task.name == "stack_object":
            tgt = agent._get_tracked_obj(task.args["target_obj_id"])
            if tgt is None:
                task.failure_reason = "STACK_TARGET_UNKNOWN"
                return "failed"
            drop_z = tgt.pos[2] + tgt.height * 0.5 + obj.height * 0.62 + 0.015
            place_pt = [tgt.pos[0], tgt.pos[1], drop_z]
        else:
            place_pt = list(task.target_ee)

        # Pre-place safety yield: if fast obstacle or Microduck is right under the drop spot, hover & wait!
        if agent._is_point_blocked_by_obstacle(place_pt, obs, margin=0.048):
            agent.safety_gate_stats["interventions"] += 1
            agent.safety_gate_stats["yields"] += 1
            task.args["_yield_return_phase"] = "descend_place"
            task.args["_yield_check_pt"] = list(place_pt)
            task.phase = "yield_obstacle"
            task.phase_timer = 0.0
            task.yield_timer = 0.0
            agent._log_slow("SAFETY-YIELD", f"放置点被障碍物/小黄鸭占据，抬高悬停等待清空")
            return "running"

        task.target_ee = place_pt
        task.target_gripper = 0.0
        # Strict fragile/table height guard: NEVER release mid-air on timer expiration if pushed high by CBF!
        is_stack = task.name == "stack_object"
        safe_release_z = (place_pt[2] + 0.035) if is_stack else min(0.122, place_pt[2] + 0.040)
        at_safe_z = ee[2] <= safe_release_z
        if (agent._dist3(ee, task.target_ee) < 0.026 and at_safe_z) or (at_safe_z and task.phase_timer > 2.6):
            task.phase = "release_open"
            task.phase_timer = 0.0
        elif task.phase_timer > 5.0 and not at_safe_z:
            # Re-attempt clean transit/descent rather than dropping mid-air!
            task.phase = "transit"
            task.phase_timer = 0.0

    elif task.phase == "release_open":
        is_stack_rel = task.name == "stack_object"
        # Strict mid-air release guard: if CBF pushed the arm upward before jaws opened,
        # re-close immediately and descend back to table instead of dropping a fragile object mid-air!
        if held is not None and not is_stack_rel and ee[2] > 0.125:
            task.target_ee = [ee[0], ee[1], max(0.055, obj.height * 0.5 + 0.02)]
            task.target_gripper = 0.0
            task.phase = "descend_place"
            task.phase_timer = 0.0
            return "running"
        task.target_ee = [ee[0], ee[1], ee[2]]
        task.target_gripper = 1.0
        if held is None and grip > 0.72:
            task.phase = "retreat"
            task.phase_timer = 0.0

    elif task.phase == "retreat":
        retreat_z = 0.31 if duck_active else 0.26
        task.target_ee = [ee[0], ee[1], retreat_z]
        task.target_gripper = 1.0
        if ee[2] >= retreat_z - 0.03 or task.phase_timer > 1.2:
            return "done"

    # --- POURING SUB-PHASES ---
    elif task.phase == "pour_move":
        dst = agent._get_tracked_obj(task.args["dst_obj_id"])
        if dst is None:
            task.failure_reason = "POUR_TARGET_UNKNOWN"
            return "failed"
        task.target_ee = [dst.pos[0] - 0.075, dst.pos[1], dst.pos[2] + dst.height + 0.12]
        task.target_gripper = 0.0
        task.target_tilt = 0.0
        if agent._dist3(ee, task.target_ee) < 0.028 or task.phase_timer > 3.2:
            task.phase = "pour_tilt"
            task.phase_timer = 0.0
            agent.emit_voice(f"开始向{dst.name_zh}平稳倾倒。", "SKILL")

    elif task.phase == "pour_tilt":
        dst = agent._get_tracked_obj(task.args["dst_obj_id"])
        if dst is None:
            task.failure_reason = "POUR_TARGET_UNKNOWN"
            return "failed"
        task.target_ee = [dst.pos[0] - 0.065, dst.pos[1], dst.pos[2] + dst.height + 0.11]
        task.target_gripper = 0.0
        task.target_tilt = 0.85
        if task.phase_timer > 1.6:
            task.phase = "pour_untilt"
            task.phase_timer = 0.0

    elif task.phase == "pour_untilt":
        task.target_tilt = 0.0
        if task.phase_timer > 0.6:
            task.args["zone_id"] = "coaster_b"
            task.phase = "transit"
            task.args["_pour_attempted"] = True
            task.name = "pick_and_place"
            task.phase_timer = 0.0

    return "running"


def recover(agent, task, sample, detail):
    if task.verify_attempts >= 3:
        return False
    oid = task.args.get("obj_id") or task.args.get("_resolved_obj_id")
    if sample["held"] is not None and sample["held"] != oid:
        return False
    task.phase = "lift" if sample["held"] else "approach_above"
    task.gentle_mode = True
    task.speed_scale = min(task.speed_scale, .7)
    if oid:
        agent.memory.learn_lesson(scope=f"obj:{oid}", rule="verify_strict",
            reason=detail, sim_time=agent.env.sim_time, speed_scale=.7, force_limit=.35)
    return True
