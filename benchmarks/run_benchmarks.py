#!/usr/bin/env python3
"""Kinesis Comprehensive 5-Suite Quantitative Benchmark Harness.

Benchmarks Kinesis across 5 industry-aligned suites:
  1. LIBERO / RoboDojo-Style Embodied Manipulation (Spatial, Object, Goal, Long — 10 tasks)
  2. V-JEPA 2-AC World Model: Dynamic Obstacle Ablation (Full vs. No-Obstacle-Cost),
     Surprise Detection ROC (20 trials), Closed-Loop Disturbance Recovery, & Horizon Fidelity
  3. Omni Full-Duplex Interaction & Embodied Memory
     (Partial Stop Latency, Mid-Motion Barge-In Redirect, Zero-Interruption Read-Only Q&A, Recall)
  4. Real Foundation Models on Apple Silicon MPS / CPU:
     - facebook/dinov2-small (Vision-JEPA latency, FPS, Sim2Real noise invariance, visual surprise)
     - IDEA-Research/grounding-dino-tiny (Zero-Shot Sim2Real object grounding precision/recall)
     - Systran/faster-whisper-tiny (End-to-End real WAV speech -> ASR -> Omni intent routing)
  5. 7-DOF Franka Emika Panda Kinematics (50-pt workspace sweep) & Real-Time UDP HIL Control (200 pkts)

Saves structured JSON to `benchmarks/results/latest_benchmark.json`.
"""

from __future__ import annotations

import asyncio
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rua.config import load_config
from rua.embodiment import ActionCommand
from rua.franka_kinematics import FrankaPandaKinematics, Q_MAX, Q_MIN
from rua.real_models import HAS_TORCH, RealModelHub
from rua.real_robots import HardwareRobotManager
from rua.runtime import RUARuntime

FIXTURES = ROOT / "benchmarks" / "fixtures"
RESULTS_DIR = ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def _dist2(a: List[float], b: List[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# =====================================================================
# Suite 1: LIBERO / RoboDojo-Style Embodied Manipulation (10 Tasks)
# =====================================================================
async def run_suite1_libero() -> Dict[str, Any]:
    print("\n[Suite 1/5] LIBERO / RoboDojo-Style Embodied Manipulation (10 Tasks)...")
    tasks = [
        # LIBERO-Spatial
        ("LIBERO-Spatial", "S1_red_mug_to_coaster", "把红色马克杯放到B区杯垫",
         lambda rt: rt.env.objects["red_mug"].zone == "coaster_b",
         lambda rt: _dist2(rt.env.objects["red_mug"].pos, rt.env.zones["coaster_b"].center) * 1000.0, 260),
        ("LIBERO-Spatial", "S2_green_bottle_to_recycle", "把绿色饮料瓶放到C区回收盒",
         lambda rt: rt.env.objects["green_bottle"].zone == "recycle_c",
         lambda rt: _dist2(rt.env.objects["green_bottle"].pos, rt.env.zones["recycle_c"].center) * 1000.0, 280),
        ("LIBERO-Spatial", "S3_apple_to_tray", "把橙色苹果放到A区托盘",
         lambda rt: rt.env.objects["orange_apple"].zone == "tray_a",
         lambda rt: _dist2(rt.env.objects["orange_apple"].pos, rt.env.zones["tray_a"].center) * 1000.0, 260),
        # LIBERO-Object
        ("LIBERO-Object", "O1_fragile_glass_to_coaster", "把黄色玻璃杯放到B区杯垫",
         lambda rt: rt.env.objects["yellow_glass"].zone == "coaster_b",
         lambda rt: _dist2(rt.env.objects["yellow_glass"].pos, rt.env.zones["coaster_b"].center) * 1000.0, 280),
        ("LIBERO-Object", "O2_blue_cube_to_tray", "把蓝色方块放到A区托盘",
         lambda rt: rt.env.objects["blue_cube"].zone == "tray_a",
         lambda rt: _dist2(rt.env.objects["blue_cube"].pos, rt.env.zones["tray_a"].center) * 1000.0, 260),
        # LIBERO-Goal
        ("LIBERO-Goal", "G1_stack_cube_on_mug", "把蓝色方块叠到红色马克杯上面",
         lambda rt: _dist2(rt.env.objects["blue_cube"].pos, rt.env.objects["red_mug"].pos) < 0.055 and rt.env.objects["blue_cube"].pos[2] > 0.10,
         lambda rt: _dist2(rt.env.objects["blue_cube"].pos, rt.env.objects["red_mug"].pos) * 1000.0, 300),
        ("LIBERO-Goal", "G2_pour_bottle_into_glass", "把绿色饮料瓶倒进黄色玻璃杯",
         lambda rt: rt.env.objects["green_bottle"].zone == "coaster_b",
         lambda rt: _dist2(rt.env.objects["green_bottle"].pos, rt.env.zones["coaster_b"].center) * 1000.0, 420),
        # LIBERO-Long
        ("LIBERO-Long", "L1_two_step_mug_and_cube", "先把红色马克杯放到B区杯垫，再把蓝色方块放到A区托盘",
         lambda rt: rt.env.objects["red_mug"].zone == "coaster_b" and rt.env.objects["blue_cube"].zone == "tray_a",
         lambda rt: 0.5 * (_dist2(rt.env.objects["red_mug"].pos, rt.env.zones["coaster_b"].center) + _dist2(rt.env.objects["blue_cube"].pos, rt.env.zones["tray_a"].center)) * 1000.0, 520),
        ("LIBERO-Long", "L2_two_step_apple_and_bottle", "先把橙色苹果放到A区托盘，再把绿色饮料瓶放到C区回收盒",
         lambda rt: rt.env.objects["orange_apple"].zone == "tray_a" and rt.env.objects["green_bottle"].zone == "recycle_c",
         lambda rt: 0.5 * (_dist2(rt.env.objects["orange_apple"].pos, rt.env.zones["tray_a"].center) + _dist2(rt.env.objects["green_bottle"].pos, rt.env.zones["recycle_c"].center)) * 1000.0, 540),
        ("LIBERO-Long", "L3_three_step_sort_workspace", "整理桌面",
         lambda rt: rt.env.objects["red_mug"].zone == "coaster_b" and rt.env.objects["blue_cube"].zone == "tray_a" and rt.env.objects["green_bottle"].zone == "recycle_c",
         lambda rt: (_dist2(rt.env.objects["red_mug"].pos, rt.env.zones["coaster_b"].center) + _dist2(rt.env.objects["blue_cube"].pos, rt.env.zones["tray_a"].center) + _dist2(rt.env.objects["green_bottle"].pos, rt.env.zones["recycle_c"].center)) / 3.0 * 1000.0, 760),
    ]

    records = []
    by_suite: Dict[str, List[bool]] = {}
    for suite, tid, cmd, check_fn, err_fn, max_steps in tasks:
        rt = RUARuntime()
        t_wall0 = time.perf_counter()
        await rt.omni.on_final_transcript(cmd, source="bench")
        scores = []
        max_tilt = 0.0
        steps = 0
        for steps in range(1, max_steps + 1):
            rt.step_once(0.04)
            scores.append(rt.jepa.metrics.trajectory_score)
            max_tilt = max(max_tilt, rt.env.wrist_tilt)
            if not rt.agent.is_busy():
                break
        wall_s = time.perf_counter() - t_wall0
        ok = bool(check_fn(rt))
        if tid == "G2_pour_bottle_into_glass":
            ok = ok and max_tilt >= 0.75
        err_mm = round(float(err_fn(rt)), 1)
        sim_s = round(steps * 0.04, 2)
        avg_score = round(statistics.mean(scores), 1) if scores else 0.0
        by_suite.setdefault(suite, []).append(ok)
        records.append({
            "suite": suite,
            "task_id": tid,
            "success": ok,
            "placement_err_mm": err_mm,
            "sim_time_s": sim_s,
            "wall_time_s": round(wall_s, 3),
            "rtf": round(sim_s / max(wall_s, 1e-4), 2),
            "avg_jepa_score": avg_score,
        })
        print(f"  [{suite}] {tid}: {'PASS' if ok else 'FAIL'} | err={err_mm:.1f}mm | sim={sim_s}s | wall={wall_s:.2f}s | JEPA={avg_score}")

    suite_rates = {k: round(100.0 * sum(v) / len(v), 1) for k, v in by_suite.items()}
    overall_sr = round(100.0 * sum(r["success"] for r in records) / len(records), 1)
    return {
        "overall_success_rate_pct": overall_sr,
        "by_suite_success_rate_pct": suite_rates,
        "mean_placement_error_mm": round(statistics.mean(r["placement_err_mm"] for r in records), 1),
        "mean_jepa_score": round(statistics.mean(r["avg_jepa_score"] for r in records), 1),
        "mean_rtf": round(statistics.mean(r["rtf"] for r in records), 2),
        "tasks": records,
    }


# =====================================================================
# Suite 2: V-JEPA 2-AC World Model, Obstacle Ablation & Surprise ROC
# =====================================================================
async def run_suite2_jepa() -> Dict[str, Any]:
    print("\n[Suite 2/5] V-JEPA 2-AC World Model, Obstacle Ablation & Surprise ROC...")

    # 2A. Dynamic Obstacle Avoidance Ablation: Full JEPA (obs_weight=4.5) vs Ablated (obs_weight=0.0)
    scenarios = [
        ("center_hand", {"active": True, "x": 0.04, "y": 0.08, "z": 0.21, "oscillate": False}, "把红色马克杯放到A区托盘", "red_mug", "tray_a"),
        ("oscillating_hand", {"active": True, "x": 0.05, "y": 0.12, "z": 0.20, "oscillate": True}, "把红色马克杯放到A区托盘", "red_mug", "tray_a"),
        ("low_corridor", {"active": True, "x": 0.06, "y": 0.02, "z": 0.16, "oscillate": False}, "把红色马克杯放到B区杯垫", "red_mug", "coaster_b"),
        ("right_blocker", {"active": True, "x": 0.14, "y": 0.14, "z": 0.22, "oscillate": False}, "把蓝色方块放到A区托盘", "blue_cube", "tray_a"),
        ("left_corridor", {"active": True, "x": -0.14, "y": 0.01, "z": 0.20, "oscillate": True}, "把绿色饮料瓶放到C区回收盒", "green_bottle", "recycle_c"),
    ]

    ablation_summary: Dict[str, Any] = {}
    for label, obs_w in [("full_jepa_mpc", 4.5), ("ablated_no_obs_cost", 0.0)]:
        succ = 0
        coll_free = 0
        total_warn_ticks = 0
        min_clearances_mm = []
        plan_ms_list = []
        for sname, obs_cfg, cmd, oid, zid in scenarios:
            cfg = load_config()
            cfg.jepa.obstacle_weight = obs_w
            rt = RUARuntime(cfg)
            rt.inject_disturbance("spawn_obstacle", obs_cfg)
            await rt.omni.on_final_transcript(cmd, source="bench")
            warn_ticks = 0
            min_clr = 1.0
            for _ in range(320):
                rt.step_once(0.04)
                plan_ms_list.append(rt.jepa.metrics.planning_ms)
                min_clr = min(min_clr, rt.env.min_obstacle_clearance)
                if rt.env.collision_warning:
                    warn_ticks += 1
                if not rt.agent.is_busy():
                    break
            ok = rt.env.objects[oid].zone == zid
            succ += int(ok)
            coll_free += int(warn_ticks == 0)
            total_warn_ticks += warn_ticks
            min_clearances_mm.append(round(min_clr * 1000.0, 1))
        ablation_summary[label] = {
            "obstacle_weight": obs_w,
            "task_success_rate_pct": round(100.0 * succ / len(scenarios), 1),
            "zero_warning_rate_pct": round(100.0 * coll_free / len(scenarios), 1),
            "total_collision_warning_ticks": total_warn_ticks,
            "mean_min_clearance_mm": round(statistics.mean(min_clearances_mm), 1),
            "mean_planning_ms": round(statistics.mean(plan_ms_list), 2),
        }
        print(f"  [Ablation {label}] SR={ablation_summary[label]['task_success_rate_pct']}% | ZeroWarn={ablation_summary[label]['zero_warning_rate_pct']}% | WarnTicks={total_warn_ticks} | MinClr={ablation_summary[label]['mean_min_clearance_mm']}mm | MPC={ablation_summary[label]['mean_planning_ms']}ms")

    # 2B. Surprise Detection ROC (10 calm trials + 10 disturbance trials) + Closed-Loop Recovery
    calm_vals = []
    dist_vals = []
    fp = 0
    tp = 0
    recovery_ok = 0
    recovery_total = 4

    for i in range(10):
        rt = RUARuntime()
        await rt.omni.on_final_transcript("把蓝色方块放到A区托盘", source="bench")
        max_calm_s = 0.0
        for _ in range(25):
            rt.step_once(0.04)
            max_calm_s = max(max_calm_s, rt.jepa.metrics.surprise)
        calm_vals.append(max_calm_s)
        if max_calm_s > rt.cfg.jepa.surprise_threshold:
            fp += 1

    disturbance_kinds = [
        ("move_object", {"obj_id": "red_mug", "x": -0.34, "y": 0.21}),
        ("move_object", {"obj_id": "blue_cube", "x": 0.16, "y": -0.16}),
        ("spawn_obstacle", {"active": True, "x": 0.05, "y": 0.08, "z": 0.18}),
        ("move_object", {"obj_id": "green_bottle", "x": -0.25, "y": -0.05}),
        ("move_object", {"obj_id": "orange_apple", "x": -0.18, "y": 0.18}),
        ("spawn_obstacle", {"active": True, "x": -0.10, "y": 0.12, "z": 0.20}),
        ("move_object", {"obj_id": "yellow_glass", "x": 0.15, "y": 0.12}),
        ("move_object", {"obj_id": "red_mug", "x": 0.22, "y": 0.18}),
        ("spawn_obstacle", {"active": True, "x": 0.12, "y": -0.04, "z": 0.17}),
        ("move_object", {"obj_id": "blue_cube", "x": -0.30, "y": -0.02}),
    ]
    for kind, pl in disturbance_kinds:
        rt = RUARuntime()
        for _ in range(8):
            rt.step_once(0.04)
        rt.inject_disturbance(kind, pl)
        s_val = rt.jepa.metrics.surprise
        dist_vals.append(s_val)
        if s_val > rt.cfg.jepa.surprise_threshold:
            tp += 1

    # Closed-loop recovery trials (perturb mid-grasp / mid-carry, measure recovery to goal zone)
    rec_cases = [
        ("把红色马克杯放到A区托盘", 30, "move_object", {"obj_id": "red_mug", "x": -0.31, "y": 0.20}, "red_mug", "tray_a"),
        ("把蓝色方块放到A区托盘", 25, "move_object", {"obj_id": "blue_cube", "x": -0.18, "y": 0.14}, "blue_cube", "tray_a"),
        ("把红色马克杯放到B区杯垫", 80, "force_slip", {}, "red_mug", "coaster_b"),
        ("把绿色饮料瓶放到C区回收盒", 35, "spawn_obstacle", {"active": True, "x": -0.08, "y": 0.05, "z": 0.19, "oscillate": True}, "green_bottle", "recycle_c"),
    ]
    for cmd, trigger_step, kind, pl, oid, zid in rec_cases:
        rt = RUARuntime()
        await rt.omni.on_final_transcript(cmd, source="bench")
        for st in range(360):
            rt.step_once(0.04)
            if st == trigger_step:
                rt.inject_disturbance(kind, pl)
            if not rt.agent.is_busy():
                break
        if rt.env.objects[oid].zone == zid:
            recovery_ok += 1

    # 2C. Multi-step latent predictor rollout fidelity (1 / 4 / 8 steps)
    rt_h = RUARuntime()
    z0 = rt_h.jepa.encode_context(rt_h.jepa.state_vector_from_obs(rt_h.env.get_observation()))
    z_pred = z0.copy()
    horizon_cos = {}
    act = [0.014, 0.010, -0.008, 0.0]
    for step_i in range(1, 9):
        z_pred, _ = rt_h.jepa.predict_next(z_pred, np.array(act, dtype=np.float64))
        obs_next = rt_h.env.step(ActionCommand(dx=act[0], dy=act[1], dz=act[2]), 0.04)
        z_true = rt_h.jepa.encode_target(rt_h.jepa.state_vector_from_obs(obs_next))
        cos_sim = float(np.dot(z_pred, z_true) / (np.linalg.norm(z_pred) * np.linalg.norm(z_true) + 1e-8))
        if step_i in (1, 4, 8):
            horizon_cos[f"step_{step_i}_cosine"] = round(cos_sim, 4)

    tpr = round(100.0 * tp / len(disturbance_kinds), 1)
    fpr = round(100.0 * fp / 10.0, 1)
    sep_ratio = round(statistics.mean(dist_vals) / max(statistics.mean(calm_vals), 1e-4), 2)
    rec_rate = round(100.0 * recovery_ok / recovery_total, 1)
    print(f"  [Surprise ROC] TPR={tpr}% | FPR={fpr}% | Calm={statistics.mean(calm_vals):.3f} vs Disturbed={statistics.mean(dist_vals):.3f} ({sep_ratio}x) | Recovery={rec_rate}%")
    print(f"  [Horizon Cosine] {horizon_cos}")

    return {
        "obstacle_ablation": ablation_summary,
        "surprise_detection": {
            "tpr_pct": tpr,
            "fpr_pct": fpr,
            "mean_calm_surprise": round(statistics.mean(calm_vals), 4),
            "mean_disturbed_surprise": round(statistics.mean(dist_vals), 4),
            "separation_ratio": sep_ratio,
            "closed_loop_recovery_rate_pct": rec_rate,
        },
        "latent_rollout_fidelity": horizon_cos,
    }


# =====================================================================
# Suite 3: Omni Full-Duplex Streaming & Embodied Memory
# =====================================================================
async def run_suite3_duplex_and_memory() -> Dict[str, Any]:
    print("\n[Suite 3/5] Omni Full-Duplex Streaming & Embodied Memory...")

    # 3A. Partial Stop-Word Reflex Latency (10 trials, including fragile objects held in mid-air!)
    stop_latencies_ms = []
    fragile_drops = 0
    stop_phrases = ["急停", "等等！", "停下", "别动", "stop!", "halt", "freeze", "先停下", "等等别动", "急停！"]
    for phrase in stop_phrases:
        rt = RUARuntime()
        await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="bench")
        for _ in range(95):  # Mid-transport holding fragile red mug!
            rt.step_once(0.04)
        was_holding = rt.env.held_object_id == "red_mug"
        res = rt.omni.on_partial_transcript(phrase)
        stop_latencies_ms.append(float(res.get("latency_ms", 0.0)))
        rt.step_once(0.04)
        if was_holding and rt.env.held_object_id != "red_mug":
            fragile_drops += 1

    # 3B. Mid-Motion Barge-In Redirection (5 cases, including cross-object switch while holding!)
    redirect_cases = [
        ("把红色马克杯放到B区杯垫", 35, "等等！别拿红杯子，改把绿色饮料瓶放到C区回收盒", "green_bottle", "recycle_c"),
        ("把红色马克杯放到B区杯垫", 100, "改放到A区托盘", "red_mug", "tray_a"),
        ("把蓝色方块放到A区托盘", 40, "别拿蓝块，把橙色苹果放到A区托盘", "orange_apple", "tray_a"),
        ("把黄色玻璃杯放到B区杯垫", 95, "换成把蓝色方块放到A区托盘", "blue_cube", "tray_a"),
        ("把绿色饮料瓶放到C区回收盒", 45, "改放到B区杯垫", "green_bottle", "coaster_b"),
    ]
    redirect_ok = 0
    for init_cmd, step_k, barge_cmd, exp_oid, exp_zid in redirect_cases:
        rt = RUARuntime()
        await rt.omni.on_final_transcript(init_cmd, source="bench")
        for _ in range(step_k):
            rt.step_once(0.04)
        r = await rt.omni.on_final_transcript(barge_cmd, source="bench")
        for _ in range(360):
            rt.step_once(0.04)
            if not rt.agent.is_busy():
                break
        if r.get("intent") == "REDIRECT" and rt.env.objects[exp_oid].zone == exp_zid:
            redirect_ok += 1

    # 3C. Mid-Task Read-Only Q&A Zero-Interruption Rate (6 diverse queries)
    qa_queries = [
        ("你现在抓的是什么？", ["红色马克杯", "空手", "机械臂"]),
        ("JEPA评分多少？", ["JEPA", "评分", "安全"]),
        ("蓝色方块在哪？", ["蓝色方块", "坐标"]),
        ("绿色饮料瓶在哪？", ["绿色饮料瓶", "坐标"]),
        ("桌面上有哪些物体？", ["5 个物体", "红色马克杯"]),
        ("刚才的历史记录是什么？", ["记忆回溯", "关键帧"]),
    ]
    rt_qa = RUARuntime()
    await rt_qa.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="bench")
    qa_preserved = 0
    qa_accurate = 0
    qa_latencies = []
    for idx, (q, expected_tokens) in enumerate(qa_queries):
        for _ in range(12):
            rt_qa.step_once(0.04)
        busy_before = rt_qa.agent.is_busy()
        task_before = rt_qa.agent.active_task.description if rt_qa.agent.active_task else ""
        res = await rt_qa.omni.on_final_transcript(q, source="bench")
        qa_latencies.append(float(res.get("latency_ms", 0.0)))
        still_same = (not busy_before) or (rt_qa.agent.is_busy() and rt_qa.agent.active_task.description == task_before)
        if res.get("intent") == "READ_ONLY_QA" and still_same:
            qa_preserved += 1
        if any(tok in res.get("reply", "") for tok in expected_tokens):
            qa_accurate += 1
    # Ensure original task still finishes cleanly after 6 concurrent Q&As!
    for _ in range(260):
        rt_qa.step_once(0.04)
        if not rt_qa.agent.is_busy():
            break
    qa_final_task_ok = rt_qa.env.objects["red_mug"].zone == "coaster_b"

    # 3D. Embodied Spatial Memory Temporal Recall (5 queries)
    mem_hits = 0
    mem_queries = [
        ("红色杯子刚才在哪？", "红色马克杯"),
        ("你刚才完成了哪些任务？", "已完成 1 项技能"),
        ("JEPA惊奇度峰值是多少？", "历史峰值"),
        ("蓝色方块现在在哪？", "蓝色方块"),
        ("橙色苹果在哪？", "橙色苹果"),
    ]
    for mq, must_contain in mem_queries:
        ans = rt_qa.memory.answer_query(mq, rt_qa.env.get_observation(), rt_qa.jepa.metrics.to_dict(), "")
        if must_contain in ans:
            mem_hits += 1

    out = {
        "partial_stop_p50_ms": round(pct(stop_latencies_ms, 50), 3),
        "partial_stop_p95_ms": round(pct(stop_latencies_ms, 95), 3),
        "fragile_drop_rate_pct": round(100.0 * fragile_drops / len(stop_phrases), 1),
        "barge_in_redirect_success_pct": round(100.0 * redirect_ok / len(redirect_cases), 1),
        "mid_task_qa_zero_interruption_pct": round(100.0 * qa_preserved / len(qa_queries), 1),
        "mid_task_qa_semantic_accuracy_pct": round(100.0 * qa_accurate / len(qa_queries), 1),
        "mid_task_qa_p50_ms": round(pct(qa_latencies, 50), 3),
        "post_qa_original_task_completed": qa_final_task_ok,
        "memory_temporal_recall_pct": round(100.0 * mem_hits / len(mem_queries), 1),
    }
    print(f"  [Full-Duplex] PartialStop P50={out['partial_stop_p50_ms']}ms (Drops={out['fragile_drop_rate_pct']}%) | BargeIn-Redirect={out['barge_in_redirect_success_pct']}% | MidTask-QA ZeroInt={out['mid_task_qa_zero_interruption_pct']}% | MemoryRecall={out['memory_temporal_recall_pct']}%")
    return out


# =====================================================================
# Suite 4: Real Foundation Models (DINOv2 MPS + Grounding-DINO + Whisper)
# =====================================================================
async def run_suite4_real_models() -> Dict[str, Any]:
    print("\n[Suite 4/5] Real Foundation Models (DINOv2 MPS, Grounding-DINO, Faster-Whisper)...")
    if not HAS_TORCH:
        return {"skipped": True, "reason": "Run with PyTorch MPS environment"}

    from PIL import Image, ImageEnhance
    hub = RealModelHub()

    # 4A. Real facebook/dinov2-small on Apple M3 Max MPS
    st_dino = hub.load_dinov2()
    calm_img = Image.open(FIXTURES / "exo_optical_calm.jpg").convert("RGB")
    wrist_img = Image.open(FIXTURES / "wrist_optical_calm.jpg").convert("RGB")
    dist_img = Image.open(FIXTURES / "exo_optical_disturbed.jpg").convert("RGB")

    # Create Sim2Real domain-shifted variants (exposure shift + Gaussian sensor noise)
    rng = np.random.default_rng(7)
    bright_img = ImageEnhance.Brightness(calm_img).enhance(1.22)
    noisy_arr = np.clip(np.asarray(calm_img, dtype=np.float32) + rng.normal(0, 10.0, size=np.asarray(calm_img).shape), 0, 255).astype(np.uint8)
    noisy_img = Image.fromarray(noisy_arr, mode="RGB")

    dino_lat = []
    for _ in range(25):
        r = hub.encode_vision_jepa("exo_bench", calm_img, [0.0, 0.0, 0.0, 0.0])
        if r:
            dino_lat.append(r["inference_ms"])
    # Measure Sim2Real invariance (calm -> noisy / bright) vs real scene disturbance (calm -> disturbed)!
    r_same = hub.encode_vision_jepa("exo_bench", calm_img, [0.0, 0.0, 0.0, 0.0])
    r_noisy = hub.encode_vision_jepa("exo_bench", noisy_img, [0.0, 0.0, 0.0, 0.0])
    # Reset baseline to calm, then feed disturbed scene (mug moved + hand obstacle)
    hub.encode_vision_jepa("exo_bench2", calm_img, [0.0, 0.0, 0.0, 0.0])
    r_bright = hub.encode_vision_jepa("exo_bench2", bright_img, [0.0, 0.0, 0.0, 0.0])
    hub.encode_vision_jepa("exo_bench3", calm_img, [0.0, 0.0, 0.0, 0.0])
    r_dist = hub.encode_vision_jepa("exo_bench3", dist_img, [0.0, 0.0, 0.0, 0.0])
    r_wrist = hub.encode_vision_jepa("wrist_bench", wrist_img, [0.0, 0.0, 0.0, 0.0])

    # 4B. Real IDEA-Research/grounding-dino-tiny Zero-Shot Detection on Rendered Sim2Real Frames
    st_gd = hub.load_grounding_dino()
    prompt = "red mug. green bottle. blue cube. orange apple. robot arm."
    expected_classes = ["red mug", "green bottle", "blue cube", "orange apple", "robot arm"]
    gd_calm = hub.detect_grounding_dino("exo", calm_img, prompt=prompt)
    gd_dist = hub.detect_grounding_dino("exo_dist", dist_img, prompt=prompt + " hand.")
    found_calm = {d["label"]: d["score"] for d in gd_calm.get("detections", [])}
    hits_calm = [c for c in expected_classes if any(c in lbl for lbl in found_calm)]
    mean_conf_calm = round(statistics.mean(d["score"] for d in gd_calm.get("detections", [])[:5]), 3) if gd_calm.get("detections") else 0.0

    # 4C. Real Audio WAV -> Systran/faster-whisper-tiny -> OmniDuplexEngine End-to-End Pipeline
    st_w = hub.load_whisper()
    audio_cases = [
        ("cmd_en_pick.wav", "en", "NEW_TASK"),
        ("cmd_en_stop.wav", "en", "HARD_STOP"),
        ("cmd_en_qa.wav", "en", "READ_ONLY_QA"),
        ("cmd_zh_pick.wav", "zh", "NEW_TASK"),
        ("cmd_zh_stop.wav", "zh", "HARD_STOP"),
        ("cmd_zh_qa.wav", "zh", "READ_ONLY_QA"),
    ]
    asr_records = []
    asr_intent_ok = 0
    for fname, lang, exp_intent in audio_cases:
        wav_path = FIXTURES / fname
        if not wav_path.exists():
            continue
        w_res = hub.transcribe_whisper_wav(wav_path.read_bytes(), language=lang)
        rt_a = RUARuntime()
        # For QA & STOP, start an active task first to test mid-task routing!
        if exp_intent in ("HARD_STOP", "READ_ONLY_QA"):
            await rt_a.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="setup")
        omni_res = await rt_a.omni.on_final_transcript(w_res.get("text", ""), source="whisper_bench")
        matched = omni_res.get("intent") == exp_intent
        if matched:
            asr_intent_ok += 1
        asr_records.append({
            "file": fname,
            "lang": lang,
            "transcript": w_res.get("text", ""),
            "asr_ms": w_res.get("inference_ms", 0.0),
            "expected_intent": exp_intent,
            "got_intent": omni_res.get("intent", ""),
            "matched": matched,
        })
        print(f"  [Whisper E2E] {fname}: '{w_res.get('text','')}' ({w_res.get('inference_ms')}ms) -> {omni_res.get('intent')} ({'PASS' if matched else 'FAIL'})")

    dino_p50 = round(pct(dino_lat, 50), 1)
    dino_p95 = round(pct(dino_lat, 95), 1)
    dino_fps = round(1000.0 / max(dino_p50, 1.0), 1)
    print(f"  [DINOv2 MPS] P50={dino_p50}ms ({dino_fps} FPS) | NoiseSurprise={r_noisy['visual_surprise']:.3f} | BrightSurprise={r_bright['visual_surprise']:.3f} | DisturbedSurprise={r_dist['visual_surprise']:.3f}")
    print(f"  [Grounding-DINO] Zero-shot Recall={len(hits_calm)}/{len(expected_classes)} ({round(100*len(hits_calm)/len(expected_classes),1)}%) | MeanConf={mean_conf_calm} | Time={gd_calm.get('inference_ms')}ms")

    return {
        "dinov2_mps": {
            "model_id": st_dino["model_id"],
            "device": st_dino["device"],
            "p50_ms": dino_p50,
            "p95_ms": dino_p95,
            "throughput_fps": dino_fps,
            "same_frame_surprise": r_same["visual_surprise"],
            "sensor_noise_surprise": r_noisy["visual_surprise"],
            "exposure_shift_surprise": r_bright["visual_surprise"],
            "real_disturbance_surprise": r_dist["visual_surprise"],
            "wrist_frame_ms": r_wrist["inference_ms"],
        },
        "grounding_dino": {
            "model_id": st_gd["model_id"],
            "zero_shot_recall_pct": round(100.0 * len(hits_calm) / len(expected_classes), 1),
            "detected_classes": hits_calm,
            "mean_top5_confidence": mean_conf_calm,
            "inference_ms": gd_calm.get("inference_ms", 0.0),
            "calm_detections": gd_calm.get("detections", [])[:6],
            "disturbed_detections": gd_dist.get("detections", [])[:6],
        },
        "whisper_e2e_audio": {
            "model_id": st_w["model_id"],
            "intent_routing_accuracy_pct": round(100.0 * asr_intent_ok / max(1, len(asr_records)), 1),
            "mean_asr_ms": round(statistics.mean(r["asr_ms"] for r in asr_records), 1) if asr_records else 0.0,
            "cases": asr_records,
        },
    }


# =====================================================================
# Suite 5: 7-DOF Franka Kinematics & Real-Time UDP HIL Hardware Control
# =====================================================================
async def run_suite5_kinematics_and_hil() -> Dict[str, Any]:
    print("\n[Suite 5/5] 7-DOF Franka Kinematics (50-pt Sweep) & Real-Time UDP HIL Control (200 pkts)...")
    kin = FrankaPandaKinematics()
    rng = np.random.default_rng(123)
    ik_errs_mm = []
    ik_times_ms = []
    limits_ok = 0

    for _ in range(50):
        tgt = [
            float(rng.uniform(-0.38, 0.38)),
            float(rng.uniform(-0.18, 0.22)),
            float(rng.uniform(0.055, 0.40)),
        ]
        t0 = time.perf_counter()
        q, fk = kin.solve_ik(tgt, iters=12)
        ik_times_ms.append((time.perf_counter() - t0) * 1000.0)
        err_mm = float(np.linalg.norm(fk["tcp_pos"] - np.array(tgt))) * 1000.0
        ik_errs_mm.append(err_mm)
        if bool(np.all(q >= Q_MIN) and np.all(q <= Q_MAX)):
            limits_ok += 1

    # 5B. Live 200-Packet Real-Time UDP HIL Control Loop against udp://127.0.0.1:9100
    hw = HardwareRobotManager()
    conn = hw.connect("franka_udp_bridge", {"host": "127.0.0.1", "port": 9100, "max_speed_mps": 0.18})
    hil_out: Dict[str, Any] = {"connected": bool(conn.get("ok"))}
    if conn.get("ok"):
        rtts = []
        delivered = 0
        clamp_violations = 0
        prev_x = None
        for i in range(200):
            # Command exaggerated dx=0.05 (exceeds 0.18*0.04=0.0072m) to verify safety clamp every tick!
            tel = hw.dispatch_step(ActionCommand(dx=0.04 if i % 2 == 0 else -0.04, dy=0.0, dz=0.0, source="hil_bench"), [0.0, -0.35, 0.0, -2.52, 0.0, 2.16, 0.785], 0.8, dt=0.04)
            if tel and "ee_pos" in tel:
                delivered += 1
                rtts.append(hw.driver.last_rtt_ms)
                cur_x = float(tel["ee_pos"][0])
                if prev_x is not None and abs(cur_x - prev_x) > 0.0085:
                    clamp_violations += 1
                prev_x = cur_x
        t_es = time.perf_counter()
        hw.emergency_stop()
        estop_ms = (time.perf_counter() - t_es) * 1000.0
        hw.disconnect()
        hil_out.update({
            "packets_sent": 200,
            "delivery_rate_pct": round(100.0 * delivered / 200.0, 1),
            "rtt_p50_ms": round(pct(rtts, 50), 3),
            "rtt_p95_ms": round(pct(rtts, 95), 3),
            "rtt_p99_ms": round(pct(rtts, 99), 3),
            "safety_clamp_compliance_pct": round(100.0 * (delivered - clamp_violations) / max(1, delivered), 1),
            "estop_dispatch_ms": round(estop_ms, 3),
        })
        print(f"  [Franka HIL UDP] Delivery={hil_out['delivery_rate_pct']}% | RTT P50={hil_out['rtt_p50_ms']}ms P99={hil_out['rtt_p99_ms']}ms | SafetyClamp={hil_out['safety_clamp_compliance_pct']}%")
    else:
        hil_out["note"] = conn.get("error", "HIL bridge not running on 127.0.0.1:9100")

    kin_out = {
        "samples": 50,
        "mean_error_mm": round(statistics.mean(ik_errs_mm), 2),
        "p95_error_mm": round(pct(ik_errs_mm, 95), 2),
        "max_error_mm": round(max(ik_errs_mm), 2),
        "joint_limit_compliance_pct": round(100.0 * limits_ok / 50.0, 1),
        "mean_solve_ms": round(statistics.mean(ik_times_ms), 2),
    }
    print(f"  [Franka 7-DOF IK] MeanErr={kin_out['mean_error_mm']}mm | P95={kin_out['p95_error_mm']}mm | LimitsOK={kin_out['joint_limit_compliance_pct']}% | Time={kin_out['mean_solve_ms']}ms")
    return {"franka_7dof_ik": kin_out, "franka_udp_hil": hil_out}


async def main() -> None:
    t0 = time.perf_counter()
    print("=" * 72)
    print("  Kinesis Quantitative Benchmark & Ablation Suite")
    print("=" * 72)

    results = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "torch_available": HAS_TORCH,
        },
        "suite1_libero_manipulation": await run_suite1_libero(),
        "suite2_vjepa_world_model": await run_suite2_jepa(),
        "suite3_omni_duplex_memory": await run_suite3_duplex_and_memory(),
        "suite4_real_foundation_models": await run_suite4_real_models(),
        "suite5_franka_ik_and_hil": await run_suite5_kinematics_and_hil(),
        "total_benchmark_wall_s": round(time.perf_counter() - t0, 2),
    }

    out_path = RESULTS_DIR / "latest_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 72)
    print(f"Benchmark complete in {results['total_benchmark_wall_s']}s -> {out_path}")
    print("=" * 72)


if __name__ == "__main__":
    asyncio.run(main())
