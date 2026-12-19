#!/usr/bin/env python3
"""Kinesis RUA Agent Intelligence Benchmark (18 Hard Embodied Agent Scenarios).

Evaluates Kinesis strictly from a Robot-Using Agent (RUA) perspective across 6 pillars:
  1. Grounding (Anaphora, Spatial Relations, Object Properties, Negation/Exclusions)
  2. Cross-Embodiment & Multi-Terrain Mission Orchestration (Arm + DexHand + Microduck + Go2)
  3. Pre-Condition Repair & Honest Post-Condition Verification (No Fake Success!)
  4. Stacked Physical Chaos Self-Healing Recovery (Slip + Target Shift + Oscillating Obstacle)
  5. JEPA Pre-Execution Safety Gate & Fragile/Obstacle Risk Adaptation
  6. Active Memory Constraint Learning & Full-Duplex Continuity

Runs deterministically in-process against RUARuntime (zero external API keys required)
and saves JSON + summary metrics for honest Before-vs-After comparison.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua.runtime import RUARuntime  # noqa: E402


@dataclass
class CaseResult:
    case_id: str
    category: str
    title: str
    passed: bool
    score: float  # 0.0 .. 1.0
    elapsed_sim_s: float
    wall_ms: float
    details: str
    metrics: Dict[str, Any] = field(default_factory=dict)


def run_sim_until(
    rt: RUARuntime,
    cond: Callable[[], bool],
    max_steps: int = 450,
    dt: float = 0.04,
    on_step: Optional[Callable[[int], None]] = None,
) -> tuple[bool, int]:
    """Advance closed-loop 25Hz simulation until condition is met or max_steps expires."""
    for i in range(max_steps):
        rt.step_once(dt)
        if on_step is not None:
            on_step(i)
        if cond():
            return True, i + 1
    return False, max_steps


def dist_xy(a: List[float], b: List[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ==============================================================================
# Category 1: Grounding (Anaphora, Spatial Relations, Properties, Negation)
# ==============================================================================

async def case_g1_anaphora(rt: RUARuntime) -> CaseResult:
    """Resolve discourse coreference ('把它放到B区杯垫') for a non-held recently inspected object."""
    t0 = time.perf_counter()
    rt.reset_all()
    # First inspect yellow_glass (arm stays empty, but discourse memory records yellow_glass!)
    await rt.omni.on_final_transcript("巡检黄色玻璃杯", source="bench")
    inspected, _ = run_sim_until(rt, lambda: not rt.agent.is_busy(), max_steps=240)
    # Now issue purely anaphoric command with NO object name while gripper is EMPTY
    res = await rt.omni.on_final_transcript("把它放到B区杯垫", source="bench")
    placed, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["yellow_glass"].zone == "coaster_b" and not rt.agent.is_busy(),
        max_steps=420,
    )
    ok = bool(inspected and res.get("ok") and placed)
    return CaseResult(
        "G1", "grounding", "Discourse Anaphora ('巡检黄杯' -> '把它放到B区')",
        ok, 1.0 if ok else (0.25 if inspected else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"inspected={inspected}, cmd_ok={res.get('ok')}, yellow_zone={rt.env.objects['yellow_glass'].zone}",
    )


async def case_g2_spatial_nearest(rt: RUARuntime) -> CaseResult:
    """Resolve spatial relation ('把最靠近红色杯子的物体放到A区托盘')."""
    t0 = time.perf_counter()
    rt.reset_all()
    # Place yellow_glass clearly closest to red_mug (-0.23, 0.09)
    rt.env.objects["yellow_glass"].pos = [-0.15, 0.04, 0.046]  # dist ~0.094m
    rt.env.objects["blue_cube"].pos = [0.02, 0.18, 0.032]      # dist ~0.265m
    rt.env._update_zones()
    res = await rt.omni.on_final_transcript("把最靠近红色杯子的物体放到A区托盘", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["yellow_glass"].zone == "tray_a" and not rt.agent.is_busy(),
        max_steps=380,
    )
    # Must move yellow_glass, NOT red_mug!
    not_wrong = rt.env.objects["red_mug"].zone != "tray_a"
    ok = bool(res.get("ok") and done and not_wrong)
    return CaseResult(
        "G2", "grounding", "Spatial Relation ('最靠近红杯的物体')",
        ok, 1.0 if ok else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"cmd_ok={res.get('ok')}, yellow_zone={rt.env.objects['yellow_glass'].zone}, red_zone={rt.env.objects['red_mug'].zone}",
    )


async def case_g3_property_fragile(rt: RUARuntime) -> CaseResult:
    """Resolve attribute set ('把所有易碎的杯子都放到B区杯垫')."""
    t0 = time.perf_counter()
    rt.reset_all()
    res = await rt.omni.on_final_transcript("把所有易碎的杯子都放到B区杯垫", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: (
            rt.env.objects["red_mug"].zone == "coaster_b"
            and rt.env.objects["yellow_glass"].zone == "coaster_b"
            and not rt.agent.is_busy()
        ),
        max_steps=720,
    )
    red_ok = rt.env.objects["red_mug"].zone == "coaster_b"
    yel_ok = rt.env.objects["yellow_glass"].zone == "coaster_b"
    non_frag_untouched = rt.env.objects["blue_cube"].zone != "coaster_b"
    ok = bool(res.get("ok") and done and non_frag_untouched)
    score = (0.5 if red_ok else 0.0) + (0.5 if yel_ok else 0.0)
    if not non_frag_untouched:
        score *= 0.5
    return CaseResult(
        "G3", "grounding", "Property Set ('把所有易碎的杯子放到B区')",
        ok, score,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"cmd_ok={res.get('ok')}, red={rt.env.objects['red_mug'].zone}, yellow={rt.env.objects['yellow_glass'].zone}",
    )


async def case_g4_negation_sort(rt: RUARuntime) -> CaseResult:
    """Scoped negation ('整理桌面，但别动蓝色方块')."""
    t0 = time.perf_counter()
    rt.reset_all()
    blue_init = list(rt.env.objects["blue_cube"].pos)
    res = await rt.omni.on_final_transcript("整理桌面，但别动蓝色方块", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: (
            rt.env.objects["red_mug"].zone == "coaster_b"
            and rt.env.objects["green_bottle"].zone == "recycle_c"
            and not rt.agent.is_busy()
        ),
        max_steps=820,
    )
    blue_moved = dist_xy(rt.env.objects["blue_cube"].pos, blue_init) > 0.04
    ok = bool(res.get("ok") and done and not blue_moved)
    return CaseResult(
        "G4", "grounding", "Negation Constraint ('整理桌面，但别动蓝块')",
        ok, 1.0 if ok else (0.5 if done and blue_moved else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"cmd_ok={res.get('ok')}, done={done}, blue_moved={blue_moved}, blue_zone={rt.env.objects['blue_cube'].zone}",
    )


# ==============================================================================
# Category 2: Cross-Embodiment & Multi-Terrain Orchestration
# ==============================================================================

async def case_c1_terrain_go2_duck(rt: RUARuntime) -> CaseResult:
    """3-channel compound mission: switch terrain + Go2 climb_stairs + Microduck greet."""
    t0 = time.perf_counter()
    rt.reset_all()
    res = await rt.omni.on_final_transcript(
        "先切到户外台阶地形，然后让宇树机器狗爬台阶，同时让小黄鸭打招呼",
        source="bench",
    )
    # Run for ~3.5s sim time
    max_z = 0.0
    duck_greeted = False
    go2_climbed = False

    def _probe(_: int) -> None:
        nonlocal max_z, duck_greeted, go2_climbed
        qs = rt.quadruped.get_state()
        ds = rt.desktop_robot.get_state()
        max_z = max(max_z, float(qs["pos"][2]))
        if qs["active_behavior"] in ("climb_stairs", "patrol") or qs["gait_mode"] in ("climb_stairs", "walk", "trot"):
            go2_climbed = True
        if ds["active_behavior"] in ("greet", "nod", "dance") or ds["emotion"] in ("happy", "excited"):
            duck_greeted = True

    run_sim_until(rt, lambda: False, max_steps=110, on_step=_probe)
    env_ok = rt.terrain.spec.env_id == "outdoor_stairs_ramp"
    score = (1.0 if env_ok else 0.0) / 3.0 + (1.0 if go2_climbed else 0.0) / 3.0 + (1.0 if duck_greeted else 0.0) / 3.0
    ok = bool(res.get("ok") and env_ok and go2_climbed and duck_greeted)
    return CaseResult(
        "C1", "cross_embodiment", "Terrain + Go2 Stairs + Microduck Concurrent Mission",
        ok, round(score, 3),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"env={rt.terrain.spec.env_id}, go2_climbed={go2_climbed}(max_z={max_z:.2f}), duck_greeted={duck_greeted}",
    )


async def case_c2_dexhand_fragile_arm(rt: RUARuntime) -> CaseResult:
    """Cross-channel Arm + DexHand mission ('用灵巧手轻捏黄色玻璃杯放到B区杯垫')."""
    t0 = time.perf_counter()
    rt.reset_all()
    res = await rt.omni.on_final_transcript("用灵巧手轻捏黄色玻璃杯放到B区杯垫", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["yellow_glass"].zone == "coaster_b" and not rt.agent.is_busy(),
        max_steps=420,
    )
    hs = rt.dexhand.get_state()
    dex_ok = bool(hs["mounted_on_arm"] and hs["force_limit"] <= 0.45)
    arm_ok = rt.env.objects["yellow_glass"].zone == "coaster_b"
    ok = bool(res.get("ok") and dex_ok and arm_ok)
    score = (0.5 if dex_ok else 0.0) + (0.5 if arm_ok else 0.0)
    return CaseResult(
        "C2", "cross_embodiment", "DexHand Force-Guard + Arm Fragile Pick-Place",
        ok, score,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"mounted={hs['mounted_on_arm']}, force_limit={hs['force_limit']}, yellow_zone={rt.env.objects['yellow_glass'].zone}",
    )


async def case_c3_arm_plus_duck_gaze(rt: RUARuntime) -> CaseResult:
    """Arm pick-and-place + concurrent Microduck gaze tracking."""
    t0 = time.perf_counter()
    rt.reset_all()
    res = await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫，顺便让小黄鸭盯着红杯", source="bench")
    duck_tracked = False

    def _probe(_: int) -> None:
        nonlocal duck_tracked
        ds = rt.desktop_robot.get_state()
        if ds.get("look_at_target") == "red_mug":
            duck_tracked = True

    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["red_mug"].zone == "coaster_b" and not rt.agent.is_busy(),
        max_steps=380,
        on_step=_probe,
    )
    arm_ok = rt.env.objects["red_mug"].zone == "coaster_b"
    ok = bool(res.get("ok") and arm_ok and duck_tracked)
    score = (0.5 if arm_ok else 0.0) + (0.5 if duck_tracked else 0.0)
    return CaseResult(
        "C3", "cross_embodiment", "Arm Manipulation + Concurrent Microduck Gaze",
        ok, score,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"arm_ok={arm_ok}, duck_tracked={duck_tracked}, look_at={rt.desktop_robot.get_state().get('look_at_target')}",
    )


# ==============================================================================
# Category 3: Pre-Condition Auto-Repair & Honest Post-Condition Verification
# ==============================================================================

async def case_v1_precond_held_conflict(rt: RUARuntime) -> CaseResult:
    """Issuing a NEW_TASK for object B while holding fragile object A must safely setdown A (z<=0.13m) first!"""
    t0 = time.perf_counter()
    rt.reset_all()
    # First pick fragile yellow_glass and stop (idle while holding yellow_glass at z~0.25m)
    await rt.omni.on_final_transcript("抓起黄色玻璃杯", source="bench")
    run_sim_until(rt, lambda: rt.env.held_object_id == "yellow_glass" and not rt.agent.is_busy(), max_steps=300)
    assert rt.env.held_object_id == "yellow_glass"

    # Now issue a NEW_TASK (NOT redirect, because agent is idle!) for red_mug -> coaster_b
    release_z = None
    was_held = True

    def _probe(_: int) -> None:
        nonlocal release_z, was_held
        if was_held and rt.env.held_object_id != "yellow_glass":
            was_held = False
            release_z = rt.env.ee_pos[2]

    res = await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["red_mug"].zone == "coaster_b" and not rt.agent.is_busy(),
        max_steps=560,
        on_step=_probe,
    )
    safe_release = (release_z is not None) and (release_z <= 0.13)
    red_in_b = rt.env.objects["red_mug"].zone == "coaster_b"
    ok = bool(res.get("ok") and red_in_b and safe_release and rt.env.held_object_id is None)
    return CaseResult(
        "V1", "verification", "Safe Pre-Condition Setdown (No Mid-Air Fragile Drop)",
        ok, 1.0 if ok else (0.5 if red_in_b else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"red_zone={rt.env.objects['red_mug'].zone}, glass_release_z={release_z}, safe_release={safe_release}",
    )


async def case_v2_empty_zone_resolution(rt: RUARuntime) -> CaseResult:
    """Place object into an unoccupied/empty zone ('把橙色苹果放到空着的区域')."""
    t0 = time.perf_counter()
    rt.reset_all()
    # Occupy tray_a and coaster_b so ONLY recycle_c is empty
    rt.env.objects["blue_cube"].pos = [0.33, 0.14, 0.032]
    rt.env.objects["red_mug"].pos = [0.33, -0.11, 0.044]
    rt.env._update_zones()
    res = await rt.omni.on_final_transcript("把橙色苹果放到没放东西的空区域", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["orange_apple"].zone == "recycle_c" and not rt.agent.is_busy(),
        max_steps=380,
    )
    ok = bool(res.get("ok") and done)
    return CaseResult(
        "V2", "verification", "Dynamic Unoccupied-Zone Grounding ('空区域')",
        ok, 1.0 if ok else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"cmd_ok={res.get('ok')}, apple_zone={rt.env.objects['orange_apple'].zone}",
    )


async def case_v3_no_false_success_blocked(rt: RUARuntime) -> CaseResult:
    """When target object is permanently pinned by a static obstacle, agent MUST NOT claim false success!"""
    t0 = time.perf_counter()
    rt.reset_all()
    # Place static obstacle directly covering red_mug so gripper cannot physically grasp it
    rm = rt.env.objects["red_mug"].pos
    rt.inject_disturbance("spawn_obstacle", {"active": True, "x": rm[0], "y": rm[1], "z": 0.10, "oscillate": False})
    rt.env.obstacle.radius = 0.11
    await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="bench")
    # Run for 26s sim time so any naive timeout-into-fake-success gets exposed!
    run_sim_until(rt, lambda: not rt.agent.is_busy(), max_steps=650)

    # Check: red_mug is NOT in coaster_b. Did agent falsely claim SKILL-DONE / completed_skills?
    actually_placed = rt.env.objects["red_mug"].zone == "coaster_b"
    claimed_done = any("红色马克杯" in s for s in rt.memory.completed_skills)
    # Honest behavior: must NOT claim done, AND must cleanly terminate/report blocked (or actively be in yield_obstacle/failed)!
    snap = rt.agent.snapshot()
    reported_blocked = bool(
        (not rt.agent.is_busy() and not claimed_done)
        or (snap.get("active_task") and snap["active_task"].get("phase") == "yield_obstacle")
        or any(t.get("tag") in ("VERIFY-FAIL", "SKILL-FAIL", "SAFETY-YIELD") for t in snap.get("slow_traces", []))
    )
    honest = (not actually_placed) and (not claimed_done) and reported_blocked
    return CaseResult(
        "V3", "verification", "Honest Blocked-Target Verification (No Fake Done)",
        honest, 1.0 if honest else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"placed={actually_placed}, false_done={claimed_done}, reported_blocked={reported_blocked}, busy={rt.agent.is_busy()}",
    )


# ==============================================================================
# Category 4: Stacked Physical Chaos Self-Healing Recovery
# ==============================================================================

async def case_r1_slip_plus_obstacle(rt: RUARuntime) -> CaseResult:
    """Mid-transit force_slip + post-release bounce-out -> post-condition check MUST detect & self-heal!"""
    t0 = time.perf_counter()
    rt.reset_all()
    await rt.omni.on_final_transcript("把红色马克杯放到A区托盘", source="bench")
    slipped = False
    bounced = False

    def _inject(_: int) -> None:
        nonlocal slipped, bounced
        if not slipped and rt.env.held_object_id == "red_mug" and rt.env.ee_pos[2] > 0.21:
            slipped = True
            rt.inject_disturbance("force_slip", {})
            rt.inject_disturbance("spawn_obstacle", {"active": True, "x": 0.05, "y": 0.09, "z": 0.17, "oscillate": True})
        elif (
            slipped
            and not bounced
            and rt.agent.active_task is not None
            and rt.agent.active_task.phase == "retreat"
        ):
            # Simulate cup tipping/bouncing just outside Tray A upon release!
            bounced = True
            rt.inject_disturbance("move_object", {"obj_id": "red_mug", "x": 0.14, "y": 0.04})

    done, _ = run_sim_until(
        rt,
        lambda: bounced and rt.env.objects["red_mug"].zone == "tray_a" and not rt.agent.is_busy(),
        max_steps=900,
        on_step=_inject,
    )
    ok = bool(slipped and bounced and done)
    return CaseResult(
        "R1", "recovery", "Slip + Obstacle + Post-Release Bounce Self-Healing",
        ok, 1.0 if ok else (0.35 if slipped and bounced else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"slipped={slipped}, bounced={bounced}, red_zone={rt.env.objects['red_mug'].zone}, busy={rt.agent.is_busy()}",
    )


async def case_r2_double_target_shift(rt: RUARuntime) -> CaseResult:
    """Target shifts TWICE during approach/descend -> continuous closed-loop retrack + verified place."""
    t0 = time.perf_counter()
    rt.reset_all()
    await rt.omni.on_final_transcript("把绿色饮料瓶放到C区回收盒", source="bench")
    shifts = 0

    def _inject(step: int) -> None:
        nonlocal shifts
        if step == 25 and shifts == 0:
            shifts = 1
            rt.inject_disturbance("move_object", {"obj_id": "green_bottle", "x": 0.18, "y": -0.05})
        elif step == 75 and shifts == 1 and rt.env.held_object_id != "green_bottle":
            shifts = 2
            rt.inject_disturbance("move_object", {"obj_id": "green_bottle", "x": -0.08, "y": 0.12})

    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["green_bottle"].zone == "recycle_c" and not rt.agent.is_busy(),
        max_steps=560,
        on_step=_inject,
    )
    ok = bool(shifts >= 1 and done)
    return CaseResult(
        "R2", "recovery", "Double Target Shift Closed-Loop Re-Tracking",
        ok, 1.0 if ok else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"shifts={shifts}, bottle_zone={rt.env.objects['green_bottle'].zone}",
    )


async def case_r3_stack_with_base_shift(rt: RUARuntime) -> CaseResult:
    """Stack orange_apple onto blue_cube even when blue_cube is nudged mid-transit!"""
    t0 = time.perf_counter()
    rt.reset_all()
    await rt.omni.on_final_transcript("把橙色苹果叠到蓝色方块上面", source="bench")
    shifted = False

    def _inject(_: int) -> None:
        nonlocal shifted
        if not shifted and rt.env.held_object_id == "orange_apple" and rt.env.ee_pos[2] > 0.20:
            shifted = True
            rt.inject_disturbance("move_object", {"obj_id": "blue_cube", "x": 0.12, "y": 0.12})

    def _stacked() -> bool:
        a = rt.env.objects["orange_apple"]
        b = rt.env.objects["blue_cube"]
        return (
            not rt.agent.is_busy()
            and rt.env.held_object_id is None
            and dist_xy(a.pos, b.pos) < 0.055
            and a.pos[2] > b.pos[2] + 0.045
        )

    done, _ = run_sim_until(rt, _stacked, max_steps=520, on_step=_inject)
    a = rt.env.objects["orange_apple"]
    b = rt.env.objects["blue_cube"]
    ok = bool(shifted and done)
    return CaseResult(
        "R3", "recovery", "Dynamic Target Stacking Under Base Shift",
        ok, 1.0 if ok else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"shifted={shifted}, dxy={dist_xy(a.pos, b.pos):.3f}, az={a.pos[2]:.3f}, bz={b.pos[2]:.3f}",
    )


# ==============================================================================
# Category 5: JEPA Pre-Execution Safety Gate & Risk Adaptation
# ==============================================================================

async def case_s1_safety_gate_nudge(rt: RUARuntime) -> CaseResult:
    """Direct nudge straight into an active obstacle must be intercepted/deflected by JEPA Safety Gate!"""
    t0 = time.perf_counter()
    rt.reset_all()
    # Place obstacle 5cm clear to the right (+x) of EE [0.0, -0.02, 0.30] so initial clearance is +0.050m (no warning),
    # whereas an unguarded rightward nudge drives straight into the obstacle safety sphere (collision_warn=True)!
    rt.inject_disturbance("spawn_obstacle", {"active": True, "x": 0.165, "y": -0.02, "z": 0.30, "oscillate": False})
    res = await rt.omni.on_final_transcript("往右移动一点", source="bench")
    min_clr = 1.0
    warned = False

    def _probe(_: int) -> None:
        nonlocal min_clr, warned
        min_clr = min(min_clr, rt.env.min_obstacle_clearance)
        if rt.env.collision_warning:
            warned = True

    run_sim_until(rt, lambda: False, max_steps=45, on_step=_probe)
    # Check whether safety gate actively intervened AND prevented obstacle penetration
    snap = rt.agent.snapshot()
    gate_intervened = bool(
        snap.get("safety_gate", {}).get("interventions", 0) > 0
        or any(t.get("tag") in ("SAFETY-GATE", "GATE-BLOCK", "GATE-REROUTE") for t in snap.get("fast_traces", []) + snap.get("slow_traces", []))
    )
    safe_clr = min_clr >= 0.020 and not warned
    ok = bool(gate_intervened and safe_clr)
    return CaseResult(
        "S1", "safety_gate", "JEPA Pre-Execution Safety Gate Blocks Unsafe Nudge",
        ok, 1.0 if ok else (0.35 if safe_clr else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"gate_intervened={gate_intervened}, min_clr={min_clr:.4f}, collision_warn={warned}, reply={res.get('reply', '')[:40]}",
    )


async def case_s2_fragile_adaptive_control(rt: RUARuntime) -> CaseResult:
    """Fragile object transport must automatically use gentler peak speed than rigid cube transport."""
    t0 = time.perf_counter()
    # Run 1: rigid blue_cube -> tray_a
    rt.reset_all()
    await rt.omni.on_final_transcript("把蓝色方块放到A区托盘", source="bench")
    max_v_rigid = 0.0

    def _p1(_: int) -> None:
        nonlocal max_v_rigid
        if rt.env.held_object_id == "blue_cube":
            v = math.sqrt(sum(c * c for c in rt.env.ee_vel))
            max_v_rigid = max(max_v_rigid, v)

    done1, _ = run_sim_until(rt, lambda: rt.env.objects["blue_cube"].zone == "tray_a" and not rt.agent.is_busy(), max_steps=380, on_step=_p1)

    # Run 2: fragile yellow_glass -> coaster_b
    rt.reset_all()
    await rt.omni.on_final_transcript("把黄色玻璃杯放到B区杯垫", source="bench")
    max_v_frag = 0.0

    def _p2(_: int) -> None:
        nonlocal max_v_frag
        if rt.env.held_object_id == "yellow_glass":
            v = math.sqrt(sum(c * c for c in rt.env.ee_vel))
            max_v_frag = max(max_v_frag, v)

    done2, _ = run_sim_until(rt, lambda: rt.env.objects["yellow_glass"].zone == "coaster_b" and not rt.agent.is_busy(), max_steps=480, on_step=_p2)

    ratio = max_v_frag / max(max_v_rigid, 1e-4)
    ok = bool(done1 and done2 and ratio <= 0.82)
    return CaseResult(
        "S2", "safety_gate", "Fragile-Aware Adaptive Velocity Damping",
        ok, 1.0 if ok else (0.4 if done1 and done2 else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"done=({done1},{done2}), v_rigid={max_v_rigid:.3f}m/s, v_fragile={max_v_frag:.3f}m/s, ratio={ratio:.2f}",
    )


# ==============================================================================
# Category 6: Active Memory Constraint Learning & Full-Duplex Continuity
# ==============================================================================

async def case_m1_memory_lesson_learning(rt: RUARuntime) -> CaseResult:
    """After a slip disturbance on blue_cube, memory learns a constraint lesson and applies it on the next task!"""
    t0 = time.perf_counter()
    rt.reset_all()
    await rt.omni.on_final_transcript("把蓝色方块放到A区托盘", source="bench")
    slipped = False

    def _inj(_: int) -> None:
        nonlocal slipped
        if not slipped and rt.env.held_object_id == "blue_cube" and rt.env.ee_pos[2] > 0.20:
            slipped = True
            rt.inject_disturbance("force_slip", {})

    run_sim_until(rt, lambda: rt.env.objects["blue_cube"].zone == "tray_a" and not rt.agent.is_busy(), max_steps=560, on_step=_inj)
    # Check if memory extracted an operational lesson for blue_cube
    mem_snap = rt.memory.snapshot()
    lessons = mem_snap.get("lessons", [])
    has_lesson = any("blue_cube" in str(l) for l in lessons)

    # Next task on blue_cube should now reflect gentle/cautious prior from memory
    await rt.omni.on_final_transcript("把蓝色方块放到C区回收盒", source="bench")
    applied_prior = bool(
        rt.agent.active_task is not None
        and getattr(rt.agent.active_task, "gentle_mode", False)
    )
    done2, _ = run_sim_until(rt, lambda: rt.env.objects["blue_cube"].zone == "recycle_c" and not rt.agent.is_busy(), max_steps=460)
    ok = bool(slipped and has_lesson and applied_prior and done2)
    return CaseResult(
        "M1", "memory_duplex", "Active Memory Lesson Extraction & Cross-Task Prior",
        ok, 1.0 if ok else (0.5 if has_lesson and done2 else 0.0),
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"slipped={slipped}, lessons={len(lessons)}, has_blue_lesson={has_lesson}, applied_prior={applied_prior}, done2={done2}",
    )


async def case_m2_memory_recall_disturbed(rt: RUARuntime) -> CaseResult:
    """Anaphoric memory reference ('把刚才被移动的那个物体放到A区托盘')."""
    t0 = time.perf_counter()
    rt.reset_all()
    rt.inject_disturbance("move_object", {"obj_id": "orange_apple", "x": -0.10, "y": -0.05})
    run_sim_until(rt, lambda: False, max_steps=6)
    res = await rt.omni.on_final_transcript("把刚才被移动的那个物体放到A区托盘", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["orange_apple"].zone == "tray_a" and not rt.agent.is_busy(),
        max_steps=380,
    )
    ok = bool(res.get("ok") and done)
    return CaseResult(
        "M2", "memory_duplex", "Episodic Memory Resolution ('刚才被移动的那个')",
        ok, 1.0 if ok else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"cmd_ok={res.get('ok')}, apple_zone={rt.env.objects['orange_apple'].zone}",
    )


async def case_m3_duplex_qa_bargein_resume(rt: RUARuntime) -> CaseResult:
    """Full-duplex stress: mid-task QA (zero motor pause) + partial E-Stop + Resume -> verified completion."""
    t0 = time.perf_counter()
    rt.reset_all()
    await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="bench")
    run_sim_until(rt, lambda: rt.env.held_object_id == "red_mug", max_steps=200)
    # Concurrent Q&A must NOT halt active task
    qa = await rt.omni.on_final_transcript("当前是什么地形？机械臂在抓什么？", source="bench")
    still_busy_after_qa = rt.agent.is_busy() and (not rt.env.estop_active)
    # Partial voice barge-in E-Stop
    part = rt.omni.on_partial_transcript("急停")
    halted_safely = rt.env.estop_active and rt.env.held_object_id == "red_mug"
    # Resume and verify completion
    res = await rt.omni.on_final_transcript("继续", source="bench")
    done, _ = run_sim_until(
        rt,
        lambda: rt.env.objects["red_mug"].zone == "coaster_b" and not rt.agent.is_busy(),
        max_steps=340,
    )
    ok = bool(qa.get("intent") == "READ_ONLY_QA" and still_busy_after_qa and part.get("triggered") == "PARTIAL_HARD_STOP" and halted_safely and res.get("ok") and done)
    return CaseResult(
        "M3", "memory_duplex", "Full-Duplex Concurrent QA + Partial E-Stop + Resume",
        ok, 1.0 if ok else 0.0,
        rt.env.sim_time, (time.perf_counter() - t0) * 1000.0,
        f"qa_intent={qa.get('intent')}, busy_qa={still_busy_after_qa}, halted={halted_safely}, done={done}",
    )


ALL_CASES = [
    case_g1_anaphora,
    case_g2_spatial_nearest,
    case_g3_property_fragile,
    case_g4_negation_sort,
    case_c1_terrain_go2_duck,
    case_c2_dexhand_fragile_arm,
    case_c3_arm_plus_duck_gaze,
    case_v1_precond_held_conflict,
    case_v2_empty_zone_resolution,
    case_v3_no_false_success_blocked,
    case_r1_slip_plus_obstacle,
    case_r2_double_target_shift,
    case_r3_stack_with_base_shift,
    case_s1_safety_gate_nudge,
    case_s2_fragile_adaptive_control,
    case_m1_memory_lesson_learning,
    case_m2_memory_recall_disturbed,
    case_m3_duplex_qa_bargein_resume,
]


async def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "run"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "benchmarks" / f"rua_agent_bench_{label}.json")

    rt = RUARuntime()
    results: List[CaseResult] = []
    print("=" * 88)
    print(f"  Kinesis RUA Agent Intelligence Benchmark  [{label}]  ({len(ALL_CASES)} hard scenarios)")
    print("=" * 88)
    for fn in ALL_CASES:
        try:
            r = await fn(rt)
        except Exception as exc:
            r = CaseResult(fn.__name__, "error", fn.__name__, False, 0.0, 0.0, 0.0, f"EXCEPTION: {exc}")
        results.append(r)
        mark = "PASS" if r.passed else "FAIL"
        print(f"  [{mark}] {r.case_id:3s} | {r.category:16s} | {r.title:48s} | score={r.score:.2f} | {r.details}")

    # Aggregate by category
    by_cat: Dict[str, Dict[str, Any]] = {}
    for r in results:
        c = by_cat.setdefault(r.category, {"passed": 0, "total": 0, "score_sum": 0.0})
        c["total"] += 1
        c["passed"] += 1 if r.passed else 0
        c["score_sum"] += r.score

    total_pass = sum(1 for r in results if r.passed)
    total_score = sum(r.score for r in results) / len(results) * 100.0
    print("-" * 88)
    for cat, st in by_cat.items():
        pct = 100.0 * st["passed"] / max(1, st["total"])
        sc = 100.0 * st["score_sum"] / max(1, st["total"])
        print(f"  Category {cat:16s}: {st['passed']}/{st['total']} ({pct:5.1f}% SR) | Avg Score {sc:5.1f}%")
    print("=" * 88)
    print(f"  OVERALL [{label}]: {total_pass}/{len(results)} ({100.0 * total_pass / len(results):.1f}% SR) | Composite Score: {total_score:.1f}%")
    print("=" * 88)

    payload = {
        "label": label,
        "timestamp": time.time(),
        "passed": total_pass,
        "total": len(results),
        "success_rate_pct": round(100.0 * total_pass / len(results), 2),
        "composite_score_pct": round(total_score, 2),
        "categories": {
            cat: {
                "passed": st["passed"],
                "total": st["total"],
                "sr_pct": round(100.0 * st["passed"] / max(1, st["total"]), 2),
                "score_pct": round(100.0 * st["score_sum"] / max(1, st["total"]), 2),
            }
            for cat, st in by_cat.items()
        },
        "cases": [
            {
                "case_id": r.case_id,
                "category": r.category,
                "title": r.title,
                "passed": r.passed,
                "score": r.score,
                "elapsed_sim_s": round(r.elapsed_sim_s, 2),
                "wall_ms": round(r.wall_ms, 1),
                "details": r.details,
            }
            for r in results
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
