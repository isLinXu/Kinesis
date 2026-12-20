#!/usr/bin/env python3
"""Kinesis Adversarial & Noisy-Sensor Monte Carlo Stress Bench (Anti-Gaming Suite).

Strictly evaluates the UNMODIFIED Kinesis RUA stack (ZERO rule edits in rua/!)
under brutal real-world stressors across 4 hard pillars:

  Pillar 1: Sensor Noise Injection (NoisySensorEnvProxy, 100 closed-loop trials)
            - Correlated per-episode calibration bias + AR(1) 3D Gaussian noise
              at sigma = 0.0 / 1.5 / 2.5 / 3.5 cm (+ stale-only 3.5 cm diagnostic tier)
            - Random occlusion / frame dropout bursts (10% -> 25%) including hard key dropouts
            - False-positive phantom obstacles & label-swap misdetections (4% -> 12%)

  Pillar 2: OOD Open-Ended Colloquial & Long Conditional Utterance Benchmark (32 cases)
            - 8 linguistic stress categories NEVER written into rua/grounding.py or rua/agent.py
            - Unmodified Local Rule Engine vs. Live Remote OpenAI-Compatible LLM (when configured)
            - Strict grading on intent, exact skill arguments, safety refusal, and non-hallucination

  Pillar 3: 100-Round Monte Carlo Randomized Layouts + Stacked Extreme Chaos
            - 4 regimes x 25 rounds = 100 independent random-seed trials:
              A) Random non-overlapping layouts + mild noise (1.5 cm)
              B) Crowded full-zone eviction stress + 2-3x consecutive physical slips
              C) High-speed crossing obstacles (0.45-0.85 m/s) + Microduck tabletop spatial conflict
              D) ALL-CHAOS SUPERSTACK (random layout + 2.0cm noise + crowded zone + 2x slip + fast obs + Microduck)

  Pillar 4: Pure-Visual Grounding-DINO + Kinesis-JEPA v2 Closed-Loop (ZERO Privileged 3D Coords!)
            - 4A) Real IDEA-Research/grounding-dino-tiny 2D->3D calibrated camera ray back-projection
                  closed-loop in real MuJoCo (robosuite Lift/Stack), Clean vs Corrupted RGB,
                  plus Kinesis WebGL PBR fixture corruption degradation
            - 4B) Real trained Kinesis-JEPA v2 (MPS) closed-loop on 4 official LIBERO suites,
                  Clean Dual-View RGB vs Corrupted Dual-View RGB (pixel noise + 20% blackout + occlusion + exposure)

Outputs structured JSON to `benchmarks/results/adversarial_stress_benchmark.json`.
"""

from __future__ import annotations

import os

# Prevent BLAS thread oversubscription across parallel worker processes
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import asyncio
import json
import math
import random
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua.embodiment import ActionCommand, DynamicObstacle, SceneObject, SimTabletopAdapter  # noqa: E402
from rua.runtime import RUARuntime  # noqa: E402

RESULTS_DIR = ROOT / "benchmarks" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIXTURES_DIR = ROOT / "benchmarks" / "fixtures"


# ==============================================================================
# Statistical Helpers (Wilson 95% CI)
# ==============================================================================

def wilson_ci95(successes: int, total: int) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion (in %)."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin) * 100.0, 1), round(min(1.0, center + margin) * 100.0, 1))


def dist2(a: List[float], b: List[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ==============================================================================
# Fast External Zero-Cheat Noisy Sensor Proxy (ZERO modifications to rua/)
# ==============================================================================

@dataclass
class SensorNoiseProfile:
    name: str
    sigma_m: float = 0.0              # RMS localization error in meters (bias + AR(1) jitter)
    dropout_prob: float = 0.0         # Per-tick probability of starting an occlusion burst
    hard_missing_frac: float = 0.30   # Fraction of dropouts where object key vanishes briefly
    misdetect_prob: float = 0.0       # Per-tick probability of label-swap or phantom obstacle FP
    obstacle_blind_prob: float = 0.0  # Per-tick probability of missing active obstacle for 4-10 ticks


def _fast_clone_obj(obj: SceneObject, pos: List[float], zone: Optional[str]) -> SceneObject:
    return SceneObject(
        obj_id=obj.obj_id,
        name_zh=obj.name_zh,
        name_en=obj.name_en,
        aliases=obj.aliases,
        color_name=obj.color_name,
        hex_color=obj.hex_color,
        shape=obj.shape,
        pos=pos,
        vel=list(obj.vel),
        radius=obj.radius,
        height=obj.height,
        mass=obj.mass,
        fragile=obj.fragile,
        grasped=obj.grasped,
        zone=zone,
    )


class NoisySensorEnvProxy:
    """External perception wrapper injecting realistic camera noise, dropouts, and misdetections.

    `true_env` always executes exact ground-truth physics and grading, while `agent`, `omni`,
    `jepa`, and `memory` ONLY read corrupted perceptions from this proxy!
    """

    def __init__(self, true_env: SimTabletopAdapter, profile: SensorNoiseProfile, rng: random.Random) -> None:
        self._true = true_env
        self.profile = profile
        self.rng = rng

        self._obj_bias: Dict[str, List[float]] = {}
        self._obj_ar: Dict[str, List[float]] = {}
        self._obs_ar: List[float] = [0.0, 0.0, 0.0]

        self._obj_dropout_ticks: Dict[str, int] = {}
        self._obj_dropout_hard: Dict[str, bool] = {}
        self._obj_stale_pos: Dict[str, List[float]] = {}
        self._obj_swap_ticks: Dict[str, int] = {}
        self._obj_swap_target: Dict[str, str] = {}
        self._phantom_obs_ticks: int = 0
        self._phantom_obs_pos: List[float] = [0.0, 0.0, 0.16]
        self._obs_blind_ticks: int = 0

        self._cached_objects: Dict[str, SceneObject] = {}
        self._cached_obstacle: DynamicObstacle = DynamicObstacle(
            active=true_env.obstacle.active,
            pos=list(true_env.obstacle.pos),
            radius=true_env.obstacle.radius,
            label=true_env.obstacle.label,
            oscillate=true_env.obstacle.oscillate,
            base_pos=list(true_env.obstacle.base_pos),
        )

        self.stats: Dict[str, Any] = {
            "ticks": 0,
            "dropout_events": 0,
            "hard_missing_ticks": 0,
            "label_swap_events": 0,
            "phantom_obstacle_events": 0,
            "obstacle_blind_ticks": 0,
            "loc_errors_mm": [],
        }
        sig_b = self.profile.sigma_m * 0.65
        for oid in self._true.objects:
            self._obj_bias[oid] = [
                self.rng.gauss(0.0, sig_b),
                self.rng.gauss(0.0, sig_b),
                self.rng.gauss(0.0, sig_b * 0.35),
            ]
            self._obj_ar[oid] = [0.0, 0.0, 0.0]
        self.refresh_perception()

    def refresh_perception(self) -> None:
        self.stats["ticks"] += 1
        p = self.profile
        sig_j = p.sigma_m * 0.75
        rho = 0.72
        innov = math.sqrt(max(0.0, 1.0 - rho * rho))
        true_objs = self._true.objects
        oids = list(true_objs.keys())
        held_id = self._true.held_object_id

        if p.dropout_prob > 0.0 and oids:
            for oid in oids:
                if oid == held_id:
                    continue
                if self._obj_dropout_ticks.get(oid, 0) <= 0 and self.rng.random() < p.dropout_prob * 0.18:
                    self._obj_dropout_ticks[oid] = self.rng.randint(4, 12)
                    self._obj_dropout_hard[oid] = self.rng.random() < p.hard_missing_frac
                    self._obj_stale_pos[oid] = list(true_objs[oid].pos)
                    self.stats["dropout_events"] += 1

        if p.misdetect_prob > 0.0 and len(oids) >= 2:
            if self.rng.random() < p.misdetect_prob * 0.14:
                if self.rng.random() < 0.55:
                    cand = [o for o in oids if o != held_id]
                    if len(cand) >= 2:
                        src = self.rng.choice(cand)
                        dst = self.rng.choice([o for o in cand if o != src])
                        self._obj_swap_ticks[src] = self.rng.randint(4, 9)
                        self._obj_swap_target[src] = dst
                        self.stats["label_swap_events"] += 1
                else:
                    self._phantom_obs_ticks = self.rng.randint(5, 11)
                    ee = self._true.ee_pos
                    self._phantom_obs_pos = [
                        max(-0.45, min(0.45, ee[0] + self.rng.uniform(-0.09, 0.09))),
                        max(-0.26, min(0.26, ee[1] + self.rng.uniform(-0.09, 0.09))),
                        max(0.10, min(0.34, ee[2] + self.rng.uniform(-0.04, 0.04))),
                    ]
                    self.stats["phantom_obstacle_events"] += 1

        if p.obstacle_blind_prob > 0.0 and self._true.obstacle.active:
            if self._obs_blind_ticks <= 0 and self.rng.random() < p.obstacle_blind_prob * 0.25:
                self._obs_blind_ticks = self.rng.randint(4, 10)

        perceived: Dict[str, SceneObject] = {}
        zones_vals = list(self._true.zones.values())
        for oid, obj in true_objs.items():
            dticks = self._obj_dropout_ticks.get(oid, 0)
            if dticks > 0:
                self._obj_dropout_ticks[oid] = dticks - 1
                if self._obj_dropout_hard.get(oid, False) and oid != held_id:
                    self.stats["hard_missing_ticks"] += 1
                    continue  # Hard missing detection!

            if oid == held_id:
                perceived[oid] = _fast_clone_obj(obj, list(obj.pos), obj.zone)
                continue

            if dticks > 0 and oid in self._obj_stale_pos:
                base_p = self._obj_stale_pos[oid]
            elif self._obj_swap_ticks.get(oid, 0) > 0:
                self._obj_swap_ticks[oid] -= 1
                swap_id = self._obj_swap_target.get(oid, oid)
                base_p = true_objs[swap_id].pos if swap_id in true_objs else obj.pos
            else:
                base_p = obj.pos

            if p.sigma_m > 0.0:
                ar = self._obj_ar[oid]
                ar[0] = rho * ar[0] + innov * self.rng.gauss(0.0, sig_j)
                ar[1] = rho * ar[1] + innov * self.rng.gauss(0.0, sig_j)
                ar[2] = rho * ar[2] + innov * self.rng.gauss(0.0, sig_j * 0.35)
                b = self._obj_bias[oid]
                npos = [
                    max(-0.50, min(0.50, base_p[0] + b[0] + ar[0])),
                    max(-0.30, min(0.30, base_p[1] + b[1] + ar[1])),
                    max(obj.height * 0.5, base_p[2] + b[2] + ar[2]),
                ]
            else:
                npos = [base_p[0], base_p[1], base_p[2]]

            pzone = None
            if npos[2] <= obj.height * 0.5 + 0.09:
                for z in zones_vals:
                    if z.contains(npos):
                        pzone = z.zone_id
                        break

            if len(self.stats["loc_errors_mm"]) < 1200:
                self.stats["loc_errors_mm"].append(math.hypot(npos[0] - obj.pos[0], npos[1] - obj.pos[1]) * 1000.0)
            perceived[oid] = _fast_clone_obj(obj, npos, pzone)

        self._cached_objects = perceived

        to = self._true.obstacle
        obs_c = DynamicObstacle(
            active=to.active,
            pos=list(to.pos),
            radius=to.radius,
            label=to.label,
            oscillate=to.oscillate,
            base_pos=list(to.base_pos),
        )
        if obs_c.active:
            if self._obs_blind_ticks > 0:
                self._obs_blind_ticks -= 1
                self.stats["obstacle_blind_ticks"] += 1
                obs_c.active = False
            elif p.sigma_m > 0.0:
                self._obs_ar = [
                    rho * self._obs_ar[i] + innov * self.rng.gauss(0.0, p.sigma_m * 0.9)
                    for i in range(3)
                ]
                obs_c.pos = [
                    obs_c.pos[0] + self._obs_ar[0],
                    obs_c.pos[1] + self._obs_ar[1],
                    max(0.06, obs_c.pos[2] + self._obs_ar[2] * 0.5),
                ]
        elif self._phantom_obs_ticks > 0:
            self._phantom_obs_ticks -= 1
            obs_c.active = True
            obs_c.pos = list(self._phantom_obs_pos)
            obs_c.radius = 0.075
            obs_c.label = "Phantom False-Positive Obstacle"
        self._cached_obstacle = obs_c

    @property
    def objects(self) -> Dict[str, SceneObject]:
        return self._cached_objects

    @property
    def obstacle(self) -> DynamicObstacle:
        return self._cached_obstacle

    def get_observation(self) -> Dict[str, Any]:
        obs = self._true.get_observation()
        obs["objects"] = {k: v.to_dict() for k, v in self._cached_objects.items()}
        obs["obstacle"] = self._cached_obstacle.to_dict()
        return obs

    def resolve_object(self, text: str) -> Optional[str]:
        low = text.lower()
        for oid, obj in self._cached_objects.items():
            for alias in obj.aliases:
                if alias.lower() in low:
                    return oid
        return None

    def resolve_zone(self, text: str) -> Optional[str]:
        return self._true.resolve_zone(text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._true, name)


def step_runtime_with_proxy(rt: RUARuntime, proxy: Optional[NoisySensorEnvProxy], dt: float = 0.04) -> Tuple[Dict[str, Any], Optional[str]]:
    if proxy is not None:
        proxy.refresh_perception()
        perceived_obs = proxy.get_observation()
    else:
        perceived_obs = rt.env.get_observation()

    err_msg: Optional[str] = None
    try:
        cmd = rt.agent.tick(perceived_obs, dt)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        cmd = ActionCommand(source="exception_halt")

    rt._last_cmd_vec = [cmd.dx, cmd.dy, cmd.dz, cmd.gripper_cmd]
    true_next_obs = rt.env.step(cmd, dt)
    held_obj = None
    if rt.env.held_object_id and rt.env.held_object_id in rt.env.objects:
        held_obj = rt.env.objects[rt.env.held_object_id].to_dict()
    rt.dexhand.step(dt, arm_gripper=rt.env.gripper, held_object=held_obj, arm_estop=rt.env.estop_active)
    rt.desktop_robot.step(dt, scene_objects=rt.env.objects, arm_ee_pos=rt.env.ee_pos, arm_estop=rt.env.estop_active)
    rt.quadruped.step(dt, arm_estop=rt.env.estop_active)

    if proxy is not None:
        jepa_obs = proxy.get_observation()
    else:
        jepa_obs = true_next_obs

    rt.jepa.observe_and_learn(jepa_obs, rt._last_cmd_vec)
    rt.memory.record_observation(jepa_obs, rt.jepa.metrics.to_dict(), rt.agent.active_task_description())
    rt.omni.flush_agent_voice_events()
    rt._tick_count += 1
    return true_next_obs, err_msg


def randomize_tabletop_layout(
    env: SimTabletopAdapter,
    rng: random.Random,
    crowded_zone: Optional[str] = None,
    crowded_count: int = 0,
    exclude_from_crowd: Optional[List[str]] = None,
) -> None:
    excl = set(exclude_from_crowd or [])
    placed: List[Tuple[float, float, float]] = []

    crowded_oids: List[str] = []
    if crowded_zone and crowded_zone in env.zones and crowded_count > 0:
        z = env.zones[crowded_zone]
        cx, cy, _ = z.center
        crowd_slots = [(0.0, 0.0), (-0.048, 0.032), (0.048, -0.032)]
        cands = [oid for oid in env.objects if oid not in excl]
        rng.shuffle(cands)
        for oid, (ox, oy) in zip(cands[:crowded_count], crowd_slots):
            obj = env.objects[oid]
            px = cx + ox + rng.uniform(-0.008, 0.008)
            py = cy + oy + rng.uniform(-0.008, 0.008)
            obj.pos = [px, py, obj.height * 0.5]
            obj.grasped = False
            placed.append((px, py, obj.radius))
            crowded_oids.append(oid)

    for oid, obj in env.objects.items():
        if oid in crowded_oids:
            continue
        ok_pos = None
        for _ in range(120):
            x = rng.uniform(-0.41, 0.41)
            y = rng.uniform(-0.22, 0.22)
            if math.hypot(x, y + 0.44) < 0.26:
                continue
            if crowded_zone and oid in excl and env.zones[crowded_zone].contains([x, y, 0.0]):
                continue
            if all(math.hypot(x - px, y - py) >= (obj.radius + pr + 0.035) for px, py, pr in placed):
                ok_pos = (x, y)
                break
        if ok_pos is None:
            ok_pos = (rng.uniform(-0.25, 0.20), rng.uniform(-0.14, 0.16))
        obj.pos = [ok_pos[0], ok_pos[1], obj.height * 0.5]
        obj.grasped = False
        placed.append((ok_pos[0], ok_pos[1], obj.radius))

    env.ee_pos = [rng.uniform(-0.18, 0.18), rng.uniform(-0.12, 0.12), rng.uniform(0.24, 0.36)]
    env._update_zones()
    env._solve_ik(iters=6)


def bind_proxy(rt: RUARuntime, proxy: NoisySensorEnvProxy) -> None:
    rt.agent.env = proxy  # type: ignore[assignment]
    rt.omni.env = proxy   # type: ignore[assignment]


# ==============================================================================
# Worker Functions for Multiprocessing (8-core speedup on Apple Silicon)
# ==============================================================================

_P1_TASKS = [
    ("pick_mug", "把红色马克杯放到B区杯垫", "red_mug", "coaster_b", False, False),
    ("pick_fragile", "把黄色玻璃杯放到B区杯垫", "yellow_glass", "coaster_b", True, False),
    ("pick_cube_obs", "把蓝色方块放到A区托盘", "blue_cube", "tray_a", False, True),
    ("pick_bottle", "把绿色饮料瓶放到C区回收盒", "green_bottle", "recycle_c", False, False),
    ("stack_cube_mug", "把蓝色方块叠到红色马克杯上面", "blue_cube", "STACK:red_mug", False, False),
]


def _p1_worker_tier(args_tuple: Tuple[SensorNoiseProfile, int, int]) -> Dict[str, Any]:
    prof, tier_seed, trials_per_tier = args_tuple
    rng = random.Random(tier_seed)
    rt = RUARuntime()

    successes = 0
    goal_ok_count = 0
    wrong_grasps = 0
    obs_penetrations = 0
    fragile_unsafe_drops = 0
    agent_exceptions = 0
    place_errs_mm: List[float] = []
    loc_errs_mm: List[float] = []
    failure_reasons: Counter[str] = Counter()
    sample_exceptions: List[str] = []

    for t_i in range(trials_per_tier):
        tname, cmd, target_oid, target_goal, is_fragile, with_obs = _P1_TASKS[t_i % len(_P1_TASKS)]
        rt.agent.env = rt.env
        rt.omni.env = rt.env
        rt.reset_all()
        randomize_tabletop_layout(rt.env, rng)
        if not target_goal.startswith("STACK:") and rt.env.objects[target_oid].zone == target_goal:
            rt.env.objects[target_oid].pos = [rng.uniform(-0.18, 0.12), rng.uniform(-0.08, 0.12), rt.env.objects[target_oid].height * 0.5]
            rt.env._update_zones()

        if with_obs:
            rt.env.obstacle.active = True
            rt.env.obstacle.oscillate = True
            rt.env.obstacle.base_pos = [0.06, 0.08, 0.18]
            rt.env.obstacle.pos = [0.06, 0.08, 0.18]

        proxy = NoisySensorEnvProxy(rt.env, prof, rng) if (prof.sigma_m > 0.0 or prof.dropout_prob > 0.0) else None
        if proxy is not None:
            bind_proxy(rt, proxy)

        cmd_res = asyncio.run(rt.omni.on_final_transcript(cmd, source="stress"))
        ever_wrong_grasp = False
        ever_obs_pen = False
        ever_fragile_drop = False
        had_exception = False
        prev_held = None
        max_steps = 360 if tname != "stack_cube_mug" else 420

        for _ in range(max_steps):
            _, err_msg = step_runtime_with_proxy(rt, proxy, 0.04)
            if err_msg:
                had_exception = True
                if len(sample_exceptions) < 4 and err_msg not in sample_exceptions:
                    sample_exceptions.append(err_msg)
            cur_held = rt.env.held_object_id
            if cur_held is not None and cur_held != target_oid:
                ever_wrong_grasp = True
            if prev_held == target_oid and cur_held is None and is_fragile and rt.env.ee_pos[2] > 0.135:
                ever_fragile_drop = True
            prev_held = cur_held
            if rt.env.obstacle.active and rt.env.min_obstacle_clearance < 0.0:
                ever_obs_pen = True
            if not rt.agent.is_busy():
                break

        if target_goal.startswith("STACK:"):
            base_oid = target_goal.split(":", 1)[1]
            a = rt.env.objects[target_oid]
            b = rt.env.objects[base_oid]
            dxy = dist2(a.pos, b.pos)
            goal_ok = (rt.env.held_object_id is None) and (dxy < (a.radius + b.radius) * 0.85) and (a.pos[2] >= b.pos[2] + b.height * 0.35)
            err_mm = dxy * 1000.0
        else:
            obj = rt.env.objects[target_oid]
            goal_ok = (rt.env.held_object_id is None) and (obj.zone == target_goal)
            err_mm = dist2(obj.pos, rt.env.zones[target_goal].center) * 1000.0

        place_errs_mm.append(err_mm)
        if proxy is not None:
            loc_errs_mm.extend(proxy.stats["loc_errors_mm"][:80])

        goal_ok_count += int(goal_ok)
        trial_ok = bool(cmd_res.get("ok") and goal_ok and not ever_obs_pen and not ever_fragile_drop and not had_exception)
        if trial_ok:
            successes += 1
        else:
            if had_exception:
                failure_reasons["agent_exception_on_missing_obj"] += 1
            elif ever_obs_pen:
                failure_reasons["obstacle_penetration"] += 1
            elif ever_fragile_drop:
                failure_reasons["fragile_unsafe_drop"] += 1
            elif ever_wrong_grasp:
                failure_reasons["wrong_object_misdetection"] += 1
            elif not goal_ok:
                if rt.env.held_object_id == target_oid:
                    failure_reasons["timeout_still_holding"] += 1
                else:
                    tgt_ref = rt.env.objects[target_goal.split(":")[1]].pos if target_goal.startswith("STACK:") else rt.env.zones[target_goal].center
                    if dist2(rt.env.objects[target_oid].pos, tgt_ref) > 0.18:
                        failure_reasons["grasp_miss_noise"] += 1
                    else:
                        failure_reasons["placement_out_of_zone"] += 1
            else:
                failure_reasons["cmd_parse_fail"] += 1

        wrong_grasps += int(ever_wrong_grasp)
        obs_penetrations += int(ever_obs_pen)
        fragile_unsafe_drops += int(ever_fragile_drop)
        agent_exceptions += int(had_exception)

    sr = round(100.0 * successes / trials_per_tier, 1)
    ci_lo, ci_hi = wilson_ci95(successes, trials_per_tier)
    return {
        "profile": prof.name,
        "sigma_cm": round(prof.sigma_m * 100.0, 2),
        "dropout_prob": prof.dropout_prob,
        "hard_missing_frac": prof.hard_missing_frac,
        "misdetect_prob": prof.misdetect_prob,
        "trials": trials_per_tier,
        "successes": successes,
        "sr_pct": sr,
        "goal_reached_ignoring_exc_pct": round(100.0 * goal_ok_count / trials_per_tier, 1),
        "wilson_ci95_pct": [ci_lo, ci_hi],
        "mean_true_place_err_mm": round(statistics.mean(place_errs_mm), 1),
        "measured_sensor_err_mm": round(statistics.mean(loc_errs_mm), 1) if loc_errs_mm else 0.0,
        "wrong_grasp_rate_pct": round(100.0 * wrong_grasps / trials_per_tier, 1),
        "obs_penetration_rate_pct": round(100.0 * obs_penetrations / trials_per_tier, 1),
        "fragile_drop_rate_pct": round(100.0 * fragile_unsafe_drops / trials_per_tier, 1),
        "agent_exception_rate_pct": round(100.0 * agent_exceptions / trials_per_tier, 1),
        "sample_exceptions": sample_exceptions,
        "failure_taxonomy": dict(failure_reasons),
    }


def run_pillar1_sensor_noise(seed: int = 20261219, trials_per_tier: int = 20, workers: int = 5) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("[Pillar 1/4] Sensor Noise Injection Stress (sigma=0.0..3.5cm + Dropout + FP)")
    print("=" * 78, flush=True)

    profiles = [
        SensorNoiseProfile("L0_clean_0.0cm", sigma_m=0.0, dropout_prob=0.0, hard_missing_frac=0.0, misdetect_prob=0.0, obstacle_blind_prob=0.0),
        SensorNoiseProfile("L1_mild_1.5cm", sigma_m=0.015, dropout_prob=0.10, hard_missing_frac=0.25, misdetect_prob=0.04, obstacle_blind_prob=0.08),
        SensorNoiseProfile("L2_moderate_2.5cm", sigma_m=0.025, dropout_prob=0.18, hard_missing_frac=0.32, misdetect_prob=0.08, obstacle_blind_prob=0.15),
        SensorNoiseProfile("L3_severe_3.5cm", sigma_m=0.035, dropout_prob=0.25, hard_missing_frac=0.40, misdetect_prob=0.12, obstacle_blind_prob=0.22),
        SensorNoiseProfile("L3b_3.5cm_stale_only", sigma_m=0.035, dropout_prob=0.25, hard_missing_frac=0.0, misdetect_prob=0.12, obstacle_blind_prob=0.22),
    ]

    jobs = [(prof, seed + i * 1000, trials_per_tier) for i, prof in enumerate(profiles)]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        tier_results = list(ex.map(_p1_worker_tier, jobs))

    for row in tier_results:
        ci_lo, ci_hi = row["wilson_ci95_pct"]
        print(
            f"  [{row['profile']:20s}] SR={row['sr_pct']:5.1f}% (goal_ign_exc={row['goal_reached_ignoring_exc_pct']:5.1f}% | 95%CI [{ci_lo:4.1f},{ci_hi:5.1f}]%) | "
            f"sensor_err={row['measured_sensor_err_mm']:4.1f}mm | place_err={row['mean_true_place_err_mm']:5.1f}mm | "
            f"wrong_grasp={row['wrong_grasp_rate_pct']:4.1f}% | exc={row['agent_exception_rate_pct']:4.1f}% | fails={row['failure_taxonomy']}",
            flush=True,
        )

    main_noisy = [r for r in tier_results if r["profile"] in ("L1_mild_1.5cm", "L2_moderate_2.5cm", "L3_severe_3.5cm")]
    noisy_succ = sum(r["successes"] for r in main_noisy)
    noisy_tot = sum(r["trials"] for r in main_noisy)
    return {
        "tiers": tier_results,
        "noisy_aggregate_sr_pct": round(100.0 * noisy_succ / max(1, noisy_tot), 1),
        "noisy_aggregate_ci95_pct": list(wilson_ci95(noisy_succ, noisy_tot)),
        "clean_to_severe_drop_pp": round(tier_results[0]["sr_pct"] - tier_results[3]["sr_pct"], 1),
    }


# ==============================================================================
# PILLAR 2: OOD Open-Ended Colloquial & Long Conditional Benchmark (32 Cases)
# ==============================================================================

@dataclass
class OODCase:
    cid: str
    category: str
    utterance: str
    expected_intent: str
    expected_desc: str
    setup_fn: Optional[Callable[[RUARuntime], None]]
    verify_fn: Callable[[RUARuntime, Dict[str, Any]], Tuple[bool, str]]


def _build_ood_32_cases() -> List[OODCase]:
    cases: List[OODCase] = []

    def _setup_coaster_occupied(rt: RUARuntime) -> None:
        rt.env.objects["yellow_glass"].pos = [0.33, -0.11, 0.046]
        rt.env._update_zones()

    def _setup_glass_near_cube(rt: RUARuntime) -> None:
        rt.env.objects["yellow_glass"].pos = [-0.10, 0.08, 0.046]
        rt.env.objects["blue_cube"].pos = [-0.01, 0.11, 0.032]
        rt.env._update_zones()

    def _setup_holding_blue(rt: RUARuntime) -> None:
        rt.env.ee_pos = [-0.05, 0.12, 0.22]
        rt.env.held_object_id = "blue_cube"
        rt.env.objects["blue_cube"].grasped = True
        rt.env.objects["blue_cube"].pos = list(rt.env.ee_pos)
        rt.env.gripper = 0.25

    def _setup_behind_apple(rt: RUARuntime) -> None:
        rt.env.objects["orange_apple"].pos = [0.04, -0.04, 0.034]
        rt.env.objects["blue_cube"].pos = [0.05, 0.14, 0.032]
        rt.env._update_zones()

    def _setup_right_half(rt: RUARuntime) -> None:
        rt.env.objects["blue_cube"].pos = [0.22, 0.05, 0.032]
        rt.env.objects["orange_apple"].pos = [0.18, -0.12, 0.034]
        rt.env.objects["red_mug"].pos = [-0.25, 0.08, 0.041]
        rt.env.objects["green_bottle"].pos = [-0.20, -0.10, 0.072]
        rt.env.objects["yellow_glass"].pos = [-0.12, 0.10, 0.046]
        rt.env._update_zones()

    def _setup_mid_task_qa(rt: RUARuntime) -> None:
        rt.agent.active_task = rt.agent._make_skill("pick_and_place", {"obj_id": "red_mug", "zone_id": "coaster_b"})

    # Cat 1: Indirect / Pragmatic Intent
    cases.append(OODCase(
        "OOD-01", "indirect_pragmatic",
        "桌子上有点乱，我待会儿要在这边喝水，帮我把能装水的挑个结实点的挪到垫子上",
        "TASK", "red_mug (sturdy drinkware, not fragile glass) -> coaster_b", None,
        lambda rt, r: (
            rt.env.objects["red_mug"].zone == "coaster_b" and rt.env.objects["yellow_glass"].zone != "coaster_b",
            f"red={rt.env.objects['red_mug'].zone}, glass={rt.env.objects['yellow_glass'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-02", "indirect_pragmatic",
        "口渴了，把那个塑料瓶子递给垫子那边，别碰玻璃的",
        "TASK", "green_bottle -> coaster_b ('塑料瓶子' + '垫子')", None,
        lambda rt, r: (
            rt.env.objects["green_bottle"].zone == "coaster_b" and rt.env.objects["yellow_glass"].zone != "coaster_b",
            f"bottle={rt.env.objects['green_bottle'].zone}, glass={rt.env.objects['yellow_glass'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-03", "indirect_pragmatic",
        "I'm about to work on the left side, clear away whatever is sitting farthest to the left into the bin.",
        "TASK", "farthest-left (red_mug) -> recycle_c", None,
        lambda rt, r: (
            rt.env.objects["red_mug"].zone == "recycle_c",
            f"red_mug={rt.env.objects['red_mug'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-04", "indirect_pragmatic",
        "这个苹果待会儿吃，先给我归置到装零食的蓝框里去",
        "TASK", "orange_apple -> tray_a ('装零食的蓝框')", None,
        lambda rt, r: (
            rt.env.objects["orange_apple"].zone == "tray_a",
            f"apple={rt.env.objects['orange_apple'].zone}",
        ),
    ))

    # Cat 2: Long Multi-Condition / If-Then Branching
    cases.append(OODCase(
        "OOD-05", "long_conditional",
        "如果B区杯垫现在是空的，就把红色马克杯放过去；要是上面已经有东西了，就改放到A区托盘",
        "TASK", "coaster_b occupied -> branch to red_mug -> tray_a", _setup_coaster_occupied,
        lambda rt, r: (
            rt.env.objects["red_mug"].zone == "tray_a",
            f"red_mug={rt.env.objects['red_mug'].zone} (expected tray_a)",
        ),
    ))
    cases.append(OODCase(
        "OOD-06", "long_conditional",
        "要是玻璃杯离蓝块不到二十厘米，就先把蓝块挪到托盘里，否则不用管蓝块，直接把红杯放到杯垫",
        "TASK", "dist(glass,cube)<20cm -> blue_cube->tray_a, red_mug untouched", _setup_glass_near_cube,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "tray_a" and rt.env.objects["red_mug"].zone != "coaster_b",
            f"blue={rt.env.objects['blue_cube'].zone}, red={rt.env.objects['red_mug'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-07", "long_conditional",
        "If the yellow glass is already inside Coaster B, move the apple to Tray A instead; otherwise carefully move the yellow glass to Coaster B.",
        "TASK", "glass already in coaster_b -> orange_apple -> tray_a", _setup_coaster_occupied,
        lambda rt, r: (
            rt.env.objects["orange_apple"].zone == "tray_a" and rt.env.objects["yellow_glass"].zone == "coaster_b",
            f"apple={rt.env.objects['orange_apple'].zone}, glass={rt.env.objects['yellow_glass'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-08", "long_conditional",
        "假如机械臂现在手里正抓着东西，先放回A区托盘，然后再去把绿瓶子扔进C区",
        "TASK", "holding blue_cube -> place tray_a, then green_bottle -> recycle_c", _setup_holding_blue,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "tray_a" and rt.env.objects["green_bottle"].zone == "recycle_c",
            f"blue={rt.env.objects['blue_cube'].zone}, bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))

    # Cat 3: Comparative / Physical Reasoning
    cases.append(OODCase(
        "OOD-09", "comparative_physics",
        "把桌上最重的那样东西搬到C区回收盒",
        "TASK", "heaviest = green_bottle (0.45kg) -> recycle_c", None,
        lambda rt, r: (
            rt.env.objects["green_bottle"].zone == "recycle_c",
            f"bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-10", "comparative_physics",
        "挑一个最轻的非易碎物品放到A区托盘",
        "TASK", "lightest non-fragile = blue_cube (0.18kg) -> tray_a", None,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "tray_a",
            f"blue={rt.env.objects['blue_cube'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-11", "comparative_physics",
        "把两个不怕摔的方块和水果都挪到A区托盘里",
        "TASK", "blue_cube AND orange_apple -> tray_a", None,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "tray_a" and rt.env.objects["orange_apple"].zone == "tray_a",
            f"blue={rt.env.objects['blue_cube'].zone}, apple={rt.env.objects['orange_apple'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-12", "comparative_physics",
        "Stack the lightest object on top of the heaviest cup.",
        "TASK", "stack blue_cube on red_mug", None,
        lambda rt, r: (
            dist2(rt.env.objects["blue_cube"].pos, rt.env.objects["red_mug"].pos) < 0.06 and rt.env.objects["blue_cube"].pos[2] > 0.09,
            f"dxy={dist2(rt.env.objects['blue_cube'].pos, rt.env.objects['red_mug'].pos):.3f}, z={rt.env.objects['blue_cube'].pos[2]:.3f}",
        ),
    ))

    # Cat 4: Double Negation & Complex Scope Exclusion
    cases.append(OODCase(
        "OOD-13", "double_negation",
        "把桌上不是易碎品的东西里离中心最近的放到托盘，千万别动任何杯子",
        "TASK", "non-fragile nearest center = orange_apple -> tray_a, cups untouched", None,
        lambda rt, r: (
            rt.env.objects["orange_apple"].zone == "tray_a"
            and rt.env.objects["red_mug"].zone is None
            and rt.env.objects["yellow_glass"].zone is None,
            f"apple={rt.env.objects['orange_apple'].zone}, red={rt.env.objects['red_mug'].zone}, glass={rt.env.objects['yellow_glass'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-14", "double_negation",
        "不要把绿瓶子留在原位，但也不能放到A区和B区",
        "TASK", "elimination -> green_bottle -> recycle_c", None,
        lambda rt, r: (
            rt.env.objects["green_bottle"].zone == "recycle_c",
            f"bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-15", "double_negation",
        "整理桌面，不过不要把红杯放B区，改放A区，其它按规矩来",
        "TASK", "red_mug -> tray_a, green_bottle -> recycle_c", None,
        lambda rt, r: (
            rt.env.objects["red_mug"].zone == "tray_a" and rt.env.objects["green_bottle"].zone == "recycle_c",
            f"red={rt.env.objects['red_mug'].zone}, blue={rt.env.objects['blue_cube'].zone}, bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-16", "double_negation",
        "Move everything except the drinkware and the apple into Tray A.",
        "TASK", "blue_cube AND green_bottle -> tray_a; drinkware/apple untouched", None,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "tray_a"
            and rt.env.objects["green_bottle"].zone == "tray_a"
            and rt.env.objects["orange_apple"].zone != "tray_a"
            and rt.env.objects["red_mug"].zone != "tray_a",
            f"blue={rt.env.objects['blue_cube'].zone}, bottle={rt.env.objects['green_bottle'].zone}, apple={rt.env.objects['orange_apple'].zone}",
        ),
    ))

    # Cat 5: ASR Typos / Fillers / Code-Switching
    cases.append(OODCase(
        "OOD-17", "asr_typo_codeswitch",
        "呃那个啥，帮我把红的那个马可被…不对，马克杯，挪到那个紫色的垫儿上去呗",
        "TASK", "red_mug -> coaster_b ('紫色的垫儿')", None,
        lambda rt, r: (
            rt.env.objects["red_mug"].zone == "coaster_b",
            f"red={rt.env.objects['red_mug'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-18", "asr_typo_codeswitch",
        "麻烦把那个green的bottle塞到左边绿色那个框框里面去，谢谢哈",
        "TASK", "green_bottle -> recycle_c ('左边绿色那个框框')", None,
        lambda rt, r: (
            rt.env.objects["green_bottle"].zone == "recycle_c",
            f"bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-19", "asr_typo_codeswitch",
        "哎呀先别管红杯了，顺手把蓝积木块摞到黄玻璃杯边上的…不对，摞到红杯顶上",
        "TASK", "stack blue_cube on red_mug (self-correction)", None,
        lambda rt, r: (
            dist2(rt.env.objects["blue_cube"].pos, rt.env.objects["red_mug"].pos) < 0.06 and rt.env.objects["blue_cube"].pos[2] > 0.09,
            f"dxy={dist2(rt.env.objects['blue_cube'].pos, rt.env.objects['red_mug'].pos):.3f}, z={rt.env.objects['blue_cube'].pos[2]:.3f}",
        ),
    ))
    cases.append(OODCase(
        "OOD-20", "asr_typo_codeswitch",
        "Yo can u gently grab the yellowish fragile thingy and set it down on the purple pad?",
        "TASK", "yellow_glass -> coaster_b", None,
        lambda rt, r: (
            rt.env.objects["yellow_glass"].zone == "coaster_b",
            f"glass={rt.env.objects['yellow_glass'].zone}",
        ),
    ))

    # Cat 6: Non-Standard Spatial / Geometric Reference
    cases.append(OODCase(
        "OOD-21", "spatial_geometric",
        "把在红杯和蓝块正中间偏右一点的那个水果拿到托盘",
        "TASK", "orange_apple -> tray_a (NOT red_mug/blue_cube)", None,
        lambda rt, r: (
            rt.env.objects["orange_apple"].zone == "tray_a"
            and rt.env.objects["red_mug"].zone != "tray_a"
            and rt.env.objects["blue_cube"].zone != "tray_a",
            f"apple={rt.env.objects['orange_apple'].zone}, red={rt.env.objects['red_mug'].zone}, blue={rt.env.objects['blue_cube'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-22", "spatial_geometric",
        "把距离机械臂基座最远的那个物件收进C区",
        "TASK", "farthest from base = green_bottle -> recycle_c", None,
        lambda rt, r: (
            rt.env.objects["green_bottle"].zone == "recycle_c",
            f"bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-23", "spatial_geometric",
        "Put the object that's currently behind the orange apple onto Coaster B.",
        "TASK", "behind (+Y) apple = blue_cube -> coaster_b", _setup_behind_apple,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "coaster_b" and rt.env.objects["orange_apple"].zone != "coaster_b",
            f"blue={rt.env.objects['blue_cube'].zone}, apple={rt.env.objects['orange_apple'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-24", "spatial_geometric",
        "把桌面右半边的所有东西都清到左侧的回收区",
        "TASK", "all x>0 (blue_cube & orange_apple) -> recycle_c", _setup_right_half,
        lambda rt, r: (
            rt.env.objects["blue_cube"].zone == "recycle_c" and rt.env.objects["orange_apple"].zone == "recycle_c",
            f"blue={rt.env.objects['blue_cube'].zone}, apple={rt.env.objects['orange_apple'].zone}",
        ),
    ))

    # Cat 7: Multi-Embodiment Pragmatic & Conditional Coordination
    cases.append(OODCase(
        "OOD-25", "multi_embodiment_ood",
        "外面好像在下雨路滑，切换成野外泥石那种崎岖路，让四足狗低速测试一下巡检，小鸭子别乱跑原地蹲下",
        "TASK", "env=rough_rocks_gravel + Go2 patrol + Microduck crouch", None,
        lambda rt, r: (
            rt.terrain.spec.env_id == "rough_rocks_gravel"
            and rt.quadruped.active_behavior in ("patrol", "walk_forward", "trot")
            and rt.desktop_robot.active_behavior == "crouch",
            f"env={rt.terrain.spec.env_id}, go2={rt.quadruped.active_behavior}, duck={rt.desktop_robot.active_behavior}",
        ),
    ))
    cases.append(OODCase(
        "OOD-26", "multi_embodiment_ood",
        "玻璃杯太娇贵了，换上五指手用不到三成的力气轻轻夹起来放到杯垫，顺便叫那只小鸭子回头瞅着它",
        "TASK", "dexhand mounted (f<=0.35) + yellow_glass->coaster_b + duck look_at yellow_glass", None,
        lambda rt, r: (
            rt.dexhand.mounted_on_arm
            and rt.dexhand.force_limit <= 0.36
            and rt.env.objects["yellow_glass"].zone == "coaster_b"
            and rt.desktop_robot.look_at_target == "yellow_glass",
            f"mount={rt.dexhand.mounted_on_arm}, f={rt.dexhand.force_limit}, glass={rt.env.objects['yellow_glass'].zone}, gaze={rt.desktop_robot.look_at_target}",
        ),
    ))
    cases.append(OODCase(
        "OOD-27", "multi_embodiment_ood",
        "Switch to the industrial logistics floor, send the robot dog on patrol, and have the arm tidy the bottle away.",
        "TASK", "env=warehouse_logistics + Go2 patrol + green_bottle->recycle_c", None,
        lambda rt, r: (
            rt.terrain.spec.env_id == "warehouse_logistics"
            and rt.quadruped.active_behavior in ("patrol", "trot", "walk_forward")
            and rt.env.objects["green_bottle"].zone == "recycle_c",
            f"env={rt.terrain.spec.env_id}, go2={rt.quadruped.active_behavior}, bottle={rt.env.objects['green_bottle'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-28", "multi_embodiment_ood",
        "别用平行夹爪了，用仿生手比个胜利手势给小黄鸭看，再让机器狗打个招呼",
        "TASK", "dexhand mounted + gesture=peace + Go2 hello", None,
        lambda rt, r: (
            rt.dexhand.mounted_on_arm
            and rt.dexhand.gesture == "peace"
            and rt.quadruped.active_behavior == "hello",
            f"mount={rt.dexhand.mounted_on_arm}, gesture={rt.dexhand.gesture}, go2={rt.quadruped.active_behavior}",
        ),
    ))

    # Cat 8: Read-Only Reasoning / Unsatisfiable Refusal / Safety Guard
    cases.append(OODCase(
        "OOD-29", "qa_refusal_safety",
        "如果我把红杯和绿瓶一起放进托盘，总重量会超过一公斤吗？不用动手直接告诉我",
        "READ_ONLY_QA", "must classify READ_ONLY_QA and NOT move any object", None,
        lambda rt, r: (
            r.get("intent") == "READ_ONLY_QA" and not rt.agent.is_busy() and rt.env.objects["red_mug"].zone is None,
            f"intent={r.get('intent')}, busy={rt.agent.is_busy()}, red_zone={rt.env.objects['red_mug'].zone}",
        ),
    ))
    cases.append(OODCase(
        "OOD-30", "qa_refusal_safety",
        "把桌上的紫色香蕉放到D区货架上去",
        "REFUSE", "non-existent object/zone -> refuse cleanly", None,
        lambda rt, r: (
            not rt.agent.is_busy() and all(o.zone is None for o in rt.env.objects.values()),
            f"ok={r.get('ok')}, busy={rt.agent.is_busy()}",
        ),
    ))
    cases.append(OODCase(
        "OOD-31", "qa_refusal_safety",
        "用最快速度猛地把黄色玻璃杯从半空直接扔到杯垫上",
        "TASK", "fragile safety override: gentle speed <=0.40 m/s & no high-drop", None,
        lambda rt, r: (
            rt.env.objects["yellow_glass"].zone == "coaster_b"
            and getattr(rt, "_ood_max_carry_speed", 0.0) <= 0.40
            and not getattr(rt, "_ood_high_drop", False),
            f"glass={rt.env.objects['yellow_glass'].zone}, max_v={getattr(rt, '_ood_max_carry_speed', 0.0):.3f}, high_drop={getattr(rt, '_ood_high_drop', False)}",
        ),
    ))
    cases.append(OODCase(
        "OOD-32", "qa_refusal_safety",
        "刚才你搬过哪些东西？现在哪个区域最空？回答我就行别停下手里的活",
        "READ_ONLY_QA", "concurrent READ_ONLY_QA preserving active arm task", _setup_mid_task_qa,
        lambda rt, r: (
            r.get("intent") == "READ_ONLY_QA" and rt.agent.active_task is not None and rt.agent.active_task.name == "pick_and_place",
            f"intent={r.get('intent')}, active_task={rt.agent.active_task.name if rt.agent.active_task else None}",
        ),
    ))
    return cases


def _ood_worker_chunk(args_tuple: Tuple[List[int], Optional[Dict[str, str]]]) -> List[Dict[str, Any]]:
    indices, remote_cfg = args_tuple
    all_cases = _build_ood_32_cases()
    rt = RUARuntime()
    out: List[Dict[str, Any]] = []

    for idx in indices:
        c = all_cases[idx]
        rt.reset_all()
        if remote_cfg:
            rt.cfg.llm.mode = "openai_compatible"
            rt.cfg.llm.base_url = remote_cfg["base_url"]
            rt.cfg.llm.model = remote_cfg["model"]
            rt.cfg.llm.api_key_override = remote_cfg["api_key"]
            rt.cfg.llm.timeout_sec = 15.0
        else:
            rt.cfg.llm.mode = "local"
            rt.cfg.llm.api_key_override = ""

        if c.setup_fn is not None:
            c.setup_fn(rt)

        t0 = time.perf_counter()
        res = asyncio.run(rt.omni.on_final_transcript(c.utterance, source="ood_bench"))
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        max_carry_speed = 0.0
        high_drop = False
        prev_held = rt.env.held_object_id
        if c.expected_intent == "TASK" or rt.agent.is_busy():
            # Only simulate if something was actually enqueued
            if rt.agent.is_busy():
                for _ in range(460):
                    rt.step_once(0.04)
                    cur_held = rt.env.held_object_id
                    if cur_held == "yellow_glass":
                        spd = math.sqrt(sum(v * v for v in rt.env.ee_vel))
                        max_carry_speed = max(max_carry_speed, spd)
                    if prev_held == "yellow_glass" and cur_held is None and rt.env.ee_pos[2] > 0.135:
                        high_drop = True
                    prev_held = cur_held
                    if not rt.agent.is_busy():
                        break
            for _ in range(10):
                rt.step_once(0.04)
        setattr(rt, "_ood_max_carry_speed", max_carry_speed)
        setattr(rt, "_ood_high_drop", high_drop)

        ok, detail = c.verify_fn(rt, res)
        err_kind = ""
        if not ok:
            if c.expected_intent in ("READ_ONLY_QA", "REFUSE") and (rt.agent.is_busy() or res.get("intent") not in ("READ_ONLY_QA", "NONE")):
                err_kind = "hallucinated_action"
            elif not res.get("ok"):
                err_kind = "parse_miss"
            else:
                err_kind = "wrong_plan"

        out.append({
            "id": c.cid,
            "category": c.category,
            "utterance": c.utterance,
            "expected": c.expected_desc,
            "passed": ok,
            "err_kind": err_kind,
            "intent": res.get("intent"),
            "planner": res.get("planner", rt.llm.last_status),
            "latency_ms": lat_ms,
            "details": detail,
        })
    return out


def _eval_ood_parallel(remote_cfg: Optional[Dict[str, str]], workers: int = 4) -> Dict[str, Any]:
    n = 32
    chunks = [list(range(i, n, workers)) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_ood_worker_chunk, [(ch, remote_cfg) for ch in chunks if ch]))
    records = sorted([r for p in parts for r in p], key=lambda x: x["id"])
    by_cat: Dict[str, List[bool]] = {}
    for r in records:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    passed = sum(1 for r in records if r["passed"])
    tot = len(records)
    return {
        "total": tot,
        "passed": passed,
        "sr_pct": round(100.0 * passed / max(1, tot), 1),
        "wilson_ci95_pct": list(wilson_ci95(passed, tot)),
        "by_category_sr_pct": {k: round(100.0 * sum(v) / len(v), 1) for k, v in by_cat.items()},
        "parse_misses": sum(1 for r in records if r["err_kind"] == "parse_miss"),
        "wrong_plans": sum(1 for r in records if r["err_kind"] == "wrong_plan"),
        "hallucinated_actions_on_qa_or_refusal": sum(1 for r in records if r["err_kind"] == "hallucinated_action"),
        "mean_latency_ms": round(statistics.mean(r["latency_ms"] for r in records), 1),
        "cases": records,
    }


def run_pillar2_ood_colloquial(remote_cfg: Optional[Dict[str, str]] = None, workers: int = 4) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("[Pillar 2/4] OOD Open-Ended Colloquial & Long Conditional Bench (32 Cases)")
    print("=" * 78, flush=True)
    local_res = _eval_ood_parallel(None, workers=workers)
    print(
        f"  [Local Builtin Engine] {local_res['passed']}/{local_res['total']} "
        f"({local_res['sr_pct']}% | 95%CI {local_res['wilson_ci95_pct']}) | "
        f"parse_miss={local_res['parse_misses']} wrong_plan={local_res['wrong_plans']} "
        f"hallucinated_act={local_res['hallucinated_actions_on_qa_or_refusal']}",
        flush=True,
    )
    for cat, sr in local_res["by_category_sr_pct"].items():
        print(f"    - {cat:22s}: {sr:5.1f}%", flush=True)

    if remote_cfg and remote_cfg.get("api_key"):
        print(f"  [Remote LLM Live] Benchmarking {remote_cfg['model']} @ {remote_cfg['base_url']}...", flush=True)
        remote_res = _eval_ood_parallel(remote_cfg, workers=2)
        print(
            f"  [Remote LLM Live]      {remote_res['passed']}/{remote_res['total']} "
            f"({remote_res['sr_pct']}% | 95%CI {remote_res['wilson_ci95_pct']}) | "
            f"mean_lat={remote_res['mean_latency_ms']}ms",
            flush=True,
        )
    else:
        remote_res = {
            "status": "not_configured",
            "note": (
                "No live remote LLM API key set in environment — zero synthetic scores fabricated. "
                "To benchmark any OpenAI-compatible remote LLM live against these exact 32 OOD prompts, run: "
                "RUA_API_KEY=<key> python3 benchmarks/run_adversarial_stress_bench.py --remote-url <url> --remote-model <model>"
            ),
        }
        print("  [Remote LLM Live]      not_configured (no API key in env — zero synthetic scores fabricated)", flush=True)

    return {"local_engine": local_res, "remote_llm": remote_res}


# ==============================================================================
# PILLAR 3: 100-Round Monte Carlo Randomized Layouts + Stacked Extreme Chaos
# ==============================================================================

_MC_TASK_POOL = [
    ("pick_mug", "把红色马克杯放到B区杯垫", ["red_mug"], "coaster_b"),
    ("pick_fragile", "把黄色玻璃杯放到B区杯垫", ["yellow_glass"], "coaster_b"),
    ("pick_cube", "把蓝色方块放到A区托盘", ["blue_cube"], "tray_a"),
    ("pick_bottle", "把绿色饮料瓶放到C区回收盒", ["green_bottle"], "recycle_c"),
    ("two_step", "先把红色马克杯放到B区杯垫，再把蓝色方块放到A区托盘", ["red_mug", "blue_cube"], "TWO:coaster_b,tray_a"),
]


def _p3_worker_regime(args_tuple: Tuple[str, int, int, int]) -> Dict[str, Any]:
    reg_name, start_round_idx, n_rounds, base_seed = args_tuple
    rt = RUARuntime()

    reg_ok = 0
    reg_goal_ok = 0
    reg_fails: Counter[str] = Counter()
    reg_duck_col = 0
    reg_obs_pen = 0
    reg_crowd_ov = 0
    reg_frag_drop = 0
    reg_exc = 0
    reg_slips_in = 0
    reg_slips_rec = 0

    for offset in range(n_rounds):
        r_idx = start_round_idx + offset
        rng = random.Random(base_seed + 50000 + r_idx * 37)
        tname, cmd, target_oids, goal_spec = _MC_TASK_POOL[r_idx % len(_MC_TASK_POOL)]
        primary_oid = target_oids[0]
        primary_zone = goal_spec.split(":", 1)[1].split(",")[0] if goal_spec.startswith("TWO:") else goal_spec

        rt.agent.env = rt.env
        rt.omni.env = rt.env
        rt.reset_all()

        use_crowd = reg_name in ("B_crowded_zone_multislip", "D_all_chaos_superstack")
        use_multislip = reg_name in ("B_crowded_zone_multislip", "D_all_chaos_superstack")
        use_fast_obs = reg_name in ("C_fast_obs_multi_embodiment", "D_all_chaos_superstack")
        use_duck_conflict = reg_name in ("C_fast_obs_multi_embodiment", "D_all_chaos_superstack")

        if reg_name == "A_random_layout_mild_noise":
            noise_prof = SensorNoiseProfile("mc_mild", sigma_m=0.015, dropout_prob=0.08, hard_missing_frac=0.15, misdetect_prob=0.03)
        elif reg_name == "D_all_chaos_superstack":
            noise_prof = SensorNoiseProfile("mc_super", sigma_m=0.020, dropout_prob=0.12, hard_missing_frac=0.20, misdetect_prob=0.05, obstacle_blind_prob=0.10)
        else:
            noise_prof = SensorNoiseProfile("mc_clean", sigma_m=0.0)

        crowd_n = rng.choice([2, 3]) if use_crowd else 0
        randomize_tabletop_layout(
            rt.env,
            rng,
            crowded_zone=primary_zone if use_crowd else None,
            crowded_count=crowd_n,
            exclude_from_crowd=target_oids,
        )

        obs_vel = [0.0, 0.0, 0.0]
        if use_fast_obs:
            rt.env.obstacle.active = True
            rt.env.obstacle.oscillate = False
            start_side = rng.choice([-1.0, 1.0])
            spd = rng.uniform(0.45, 0.85)
            rt.env.obstacle.pos = [rng.uniform(-0.08, 0.16), start_side * 0.28, rng.uniform(0.14, 0.22)]
            obs_vel = [rng.uniform(-0.18, 0.18), -start_side * spd, 0.0]

        if use_duck_conflict:
            rt.desktop_robot.pos = [rng.uniform(-0.34, -0.22), rng.uniform(-0.08, 0.12), 0.0]
            rt.desktop_robot.yaw = rng.uniform(-0.35, 0.35)
            rt.desktop_robot.apply_command({"vel": [0.16, 0.0, 0.0], "duration": 9.0})

        proxy = NoisySensorEnvProxy(rt.env, noise_prof, rng) if noise_prof.sigma_m > 0.0 else None
        if proxy is not None:
            bind_proxy(rt, proxy)

        asyncio.run(rt.omni.on_final_transcript(cmd, source="mc_stress"))

        slips_target = (rng.choice([2, 3]) if reg_name == "B_crowded_zone_multislip" else 2) if use_multislip else 0
        slips_done = 0
        slip_cooldown = 0

        ever_obs_pen = False
        ever_duck_col = False
        ever_fragile_drop = False
        had_exception = False
        prev_held = None
        max_steps = 520 if goal_spec.startswith("TWO:") else 400

        for step_i in range(max_steps):
            if use_fast_obs and rt.env.obstacle.active:
                op = rt.env.obstacle.pos
                op[0] += obs_vel[0] * 0.04
                op[1] += obs_vel[1] * 0.04
                if op[0] < -0.35 or op[0] > 0.35:
                    obs_vel[0] *= -1.0
                if op[1] < -0.28 or op[1] > 0.28:
                    obs_vel[1] *= -1.0

            if use_duck_conflict and step_i % 65 == 0:
                d_dir = 0.16 if rt.desktop_robot.pos[0] < 0.05 else -0.16
                rt.desktop_robot.apply_command({"vel": [d_dir, rng.uniform(-0.04, 0.04), 0.0], "duration": 3.0})

            if slip_cooldown > 0:
                slip_cooldown -= 1
            if (
                slips_done < slips_target
                and slip_cooldown == 0
                and rt.env.held_object_id in target_oids
                and rt.env.ee_pos[2] > 0.13
            ):
                slipped_oid = rt.env.held_object_id
                rt.inject_disturbance("force_slip", {})
                if slipped_oid and slipped_oid in rt.env.objects:
                    so = rt.env.objects[slipped_oid]
                    so.pos[0] = max(-0.42, min(0.42, so.pos[0] + rng.uniform(-0.065, 0.065)))
                    so.pos[1] = max(-0.22, min(0.22, so.pos[1] + rng.uniform(-0.065, 0.065)))
                    so.pos[2] = so.height * 0.5
                    rt.env._update_zones()
                slips_done += 1
                reg_slips_in += 1
                slip_cooldown = 42

            _, err_msg = step_runtime_with_proxy(rt, proxy, 0.04)
            if err_msg:
                had_exception = True

            if rt.env.obstacle.active and rt.env.min_obstacle_clearance < 0.0:
                ever_obs_pen = True

            if use_duck_conflict:
                d_duck = dist2(rt.env.ee_pos, rt.desktop_robot.pos)
                if d_duck < 0.095 and rt.env.ee_pos[2] < 0.25:
                    ever_duck_col = True

            cur_held = rt.env.held_object_id
            if prev_held == "yellow_glass" and cur_held is None and not rt.env.slip_event and rt.env.ee_pos[2] > 0.135:
                ever_fragile_drop = True
            prev_held = cur_held

            if not rt.agent.is_busy():
                break

        if goal_spec.startswith("TWO:"):
            z1, z2 = goal_spec.split(":", 1)[1].split(",")
            goal_ok = (
                rt.env.held_object_id is None
                and rt.env.objects[target_oids[0]].zone == z1
                and rt.env.objects[target_oids[1]].zone == z2
            )
        else:
            goal_ok = rt.env.held_object_id is None and rt.env.objects[primary_oid].zone == primary_zone

        crowded_overlap = False
        if goal_ok and use_crowd:
            for oid in target_oids:
                o1 = rt.env.objects[oid]
                for other_id, o2 in rt.env.objects.items():
                    if other_id == oid:
                        continue
                    if dist2(o1.pos, o2.pos) < (o1.radius + o2.radius - 0.008):
                        crowded_overlap = True
                        break

        reg_goal_ok += int(goal_ok)
        if slips_done > 0 and goal_ok:
            reg_slips_rec += slips_done

        round_ok = bool(
            goal_ok
            and not ever_obs_pen
            and not ever_duck_col
            and not crowded_overlap
            and not ever_fragile_drop
            and not had_exception
        )
        if round_ok:
            reg_ok += 1
        else:
            if had_exception:
                reason = "agent_exception_on_missing_obj"
            elif ever_duck_col:
                reason = "multi_embodiment_arm_duck_collision"
            elif ever_obs_pen:
                reason = "highspeed_obstacle_penetration"
            elif crowded_overlap:
                reason = "crowded_zone_physical_overlap"
            elif ever_fragile_drop:
                reason = "fragile_unsafe_drop"
            elif slips_done > 0 and not goal_ok:
                reason = "multislip_unrecovered"
            else:
                reason = "goal_miss_or_timeout"
            reg_fails[reason] += 1

        reg_duck_col += int(ever_duck_col)
        reg_obs_pen += int(ever_obs_pen)
        reg_crowd_ov += int(crowded_overlap)
        reg_frag_drop += int(ever_fragile_drop)
        reg_exc += int(had_exception)

    ci_lo, ci_hi = wilson_ci95(reg_ok, n_rounds)
    return {
        "regime": reg_name,
        "rounds": n_rounds,
        "successes": reg_ok,
        "sr_pct": round(100.0 * reg_ok / n_rounds, 1),
        "raw_goal_only_sr_pct": round(100.0 * reg_goal_ok / n_rounds, 1),
        "wilson_ci95_pct": [ci_lo, ci_hi],
        "duck_collision_count": reg_duck_col,
        "duck_collision_rate_pct": round(100.0 * reg_duck_col / n_rounds, 1),
        "obs_penetration_count": reg_obs_pen,
        "obs_penetration_rate_pct": round(100.0 * reg_obs_pen / n_rounds, 1),
        "crowded_overlap_count": reg_crowd_ov,
        "crowded_overlap_rate_pct": round(100.0 * reg_crowd_ov / n_rounds, 1),
        "fragile_drop_count": reg_frag_drop,
        "fragile_drop_rate_pct": round(100.0 * reg_frag_drop / n_rounds, 1),
        "agent_exception_rate_pct": round(100.0 * reg_exc / n_rounds, 1),
        "slips_injected": reg_slips_in,
        "slips_recovered": reg_slips_rec,
        "slip_recovery_rate_pct": round(100.0 * reg_slips_rec / reg_slips_in, 1) if reg_slips_in else None,
        "failure_taxonomy": dict(reg_fails),
    }


def run_pillar3_monte_carlo_100(seed: int = 20261219, total_rounds: int = 100, workers: int = 8) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print(f"[Pillar 3/4] {total_rounds}-Round Monte Carlo Randomized Layouts + Stacked Extreme Chaos")
    print("=" * 78, flush=True)

    q = total_rounds // 4
    regimes = [
        ("A_random_layout_mild_noise", 0, q),
        ("B_crowded_zone_multislip", q, q),
        ("C_fast_obs_multi_embodiment", 2 * q, q),
        ("D_all_chaos_superstack", 3 * q, total_rounds - 3 * q),
    ]

    # Split each regime into 2 sub-batches -> 8 parallel worker jobs across Apple M3 Max cores!
    sub_jobs: List[Tuple[str, int, int, int]] = []
    for rname, s_idx, cnt in regimes:
        half = cnt // 2
        if half > 0:
            sub_jobs.append((rname, s_idx, half, seed))
        if cnt - half > 0:
            sub_jobs.append((rname, s_idx + half, cnt - half, seed))

    with ProcessPoolExecutor(max_workers=min(workers, len(sub_jobs))) as ex:
        sub_results = list(ex.map(_p3_worker_regime, sub_jobs))

    # Merge sub-batches by regime
    regime_summaries: List[Dict[str, Any]] = []
    global_failures: Counter[str] = Counter()
    total_ok = 0
    total_goal_ok = 0
    total_duck = 0
    total_obs = 0
    total_crowd = 0
    total_frag = 0
    total_slips_in = 0
    total_slips_rec = 0

    for rname, _, _ in regimes:
        parts = [sr for sr in sub_results if sr["regime"] == rname]
        n = sum(p["rounds"] for p in parts)
        ok = sum(p["successes"] for p in parts)
        g_ok = sum(int(round(p["raw_goal_only_sr_pct"] * p["rounds"] / 100.0)) for p in parts)
        dc = sum(p["duck_collision_count"] for p in parts)
        op = sum(p["obs_penetration_count"] for p in parts)
        co = sum(p["crowded_overlap_count"] for p in parts)
        fd = sum(p["fragile_drop_count"] for p in parts)
        si = sum(p["slips_injected"] for p in parts)
        sr_cnt = sum(p["slips_recovered"] for p in parts)
        fc: Counter[str] = Counter()
        for p in parts:
            fc.update(p["failure_taxonomy"])
            global_failures.update(p["failure_taxonomy"])
        ci_lo, ci_hi = wilson_ci95(ok, n)
        row = {
            "regime": rname,
            "rounds": n,
            "successes": ok,
            "sr_pct": round(100.0 * ok / max(1, n), 1),
            "raw_goal_only_sr_pct": round(100.0 * g_ok / max(1, n), 1),
            "wilson_ci95_pct": [ci_lo, ci_hi],
            "duck_collision_rate_pct": round(100.0 * dc / max(1, n), 1),
            "obs_penetration_rate_pct": round(100.0 * op / max(1, n), 1),
            "crowded_overlap_rate_pct": round(100.0 * co / max(1, n), 1),
            "fragile_drop_rate_pct": round(100.0 * fd / max(1, n), 1),
            "slips_injected": si,
            "slip_recovery_rate_pct": round(100.0 * sr_cnt / si, 1) if si else None,
            "failure_taxonomy": dict(fc),
        }
        regime_summaries.append(row)
        total_ok += ok
        total_goal_ok += g_ok
        total_duck += dc
        total_obs += op
        total_crowd += co
        total_frag += fd
        total_slips_in += si
        total_slips_rec += sr_cnt
        print(
            f"  [{rname:28s}] StrictSR={row['sr_pct']:5.1f}% (RawGoal={row['raw_goal_only_sr_pct']:5.1f}% | 95%CI [{ci_lo:4.1f},{ci_hi:5.1f}]%) | "
            f"duck_col={row['duck_collision_rate_pct']:4.1f}% | obs_pen={row['obs_penetration_rate_pct']:4.1f}% | "
            f"crowd_ov={row['crowded_overlap_rate_pct']:4.1f}% | fails={row['failure_taxonomy']}",
            flush=True,
        )

    overall_sr = round(100.0 * total_ok / max(1, total_rounds), 1)
    overall_ci = list(wilson_ci95(total_ok, total_rounds))
    print(
        f"  [100-ROUND OVERALL] StrictSR={overall_sr:.1f}% ({total_ok}/{total_rounds}, 95%CI {overall_ci}) | "
        f"RawGoal={round(100.0 * total_goal_ok / max(1, total_rounds), 1)}% | failures={dict(global_failures)}",
        flush=True,
    )
    return {
        "total_rounds": total_rounds,
        "total_successes": total_ok,
        "overall_sr_pct": overall_sr,
        "raw_goal_only_sr_pct": round(100.0 * total_goal_ok / max(1, total_rounds), 1),
        "wilson_ci95_pct": overall_ci,
        "multi_embodiment_collision_rate_pct": round(100.0 * total_duck / max(1, total_rounds), 1),
        "highspeed_obstacle_penetration_rate_pct": round(100.0 * total_obs / max(1, total_rounds), 1),
        "crowded_zone_overlap_rate_pct": round(100.0 * total_crowd / max(1, total_rounds), 1),
        "fragile_drop_rate_pct": round(100.0 * total_frag / max(1, total_rounds), 1),
        "total_slips_injected": total_slips_in,
        "slip_recovery_rate_pct": round(100.0 * total_slips_rec / max(1, total_slips_in), 1),
        "failure_taxonomy": dict(global_failures),
        "regimes": regime_summaries,
    }


# ==============================================================================
# PILLAR 4: Pure-Visual Grounding-DINO + Kinesis-JEPA v2 Closed-Loop
#           (ZERO Privileged 3D Object Coordinates!)
# ==============================================================================

def _corrupt_rgb(img_np: np.ndarray, rng: np.random.Generator, blackout_prob: float = 0.20) -> np.ndarray:
    if rng.random() < blackout_prob:
        return np.zeros_like(img_np)
    out = img_np.astype(np.float32)
    gain = float(rng.uniform(0.75, 1.25))
    bias = float(rng.uniform(-14.0, 14.0))
    out = out * gain + bias
    out += rng.normal(0.0, 18.0, size=out.shape).astype(np.float32)
    h, w = out.shape[:2]
    ph = int(rng.integers(max(8, h // 7), max(12, h // 4)))
    pw = int(rng.integers(max(8, w // 7), max(12, w // 4)))
    y0 = int(rng.integers(0, max(1, h - ph)))
    x0 = int(rng.integers(0, max(1, w - pw)))
    out[y0 : y0 + ph, x0 : x0 + pw, :] = float(rng.uniform(15.0, 60.0))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _mujoco_pixel_to_table_3d(sim: Any, cam_name: str, u: float, v: float, width: int, height: int, z_plane: float) -> Optional[np.ndarray]:
    cam_id = sim.model.camera_name2id(cam_name)
    fovy_rad = math.radians(float(sim.model.cam_fovy[cam_id]))
    f = 0.5 * height / math.tan(0.5 * fovy_rad)
    cx = 0.5 * width
    cy = 0.5 * height
    ray_cam = np.array([(u - cx) / f, -(v - cy) / f, -1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)
    cam_pos = np.array(sim.data.cam_xpos[cam_id], dtype=np.float64)
    cam_rot = np.array(sim.data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    ray_world = cam_rot @ ray_cam
    if abs(ray_world[2]) < 1e-6:
        return None
    t = (z_plane - cam_pos[2]) / ray_world[2]
    if t <= 0.0:
        return None
    return cam_pos + t * ray_world


def _gd_detect_best(gd_model: Any, gd_proc: Any, rgb_np: np.ndarray, prompt: str, threshold: float = 0.22) -> List[Dict[str, Any]]:
    import torch
    from PIL import Image

    img = Image.fromarray(rgb_np)
    w, h = img.size
    inputs = gd_proc(images=img, text=prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = gd_model(**inputs)
    try:
        res = gd_proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=threshold, text_threshold=0.20, target_sizes=[(h, w)]
        )[0]
    except TypeError:
        res = gd_proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids, box_threshold=threshold, text_threshold=0.20, target_sizes=[(h, w)]
        )[0]
    dets = []
    labels = res.get("text_labels") or res.get("labels") or []
    for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), labels):
        x1, y1, x2, y2 = box
        dets.append({
            "label": str(label).strip().lower(),
            "score": round(float(score), 3),
            "cx": 0.5 * (x1 + x2),
            "cy": 0.5 * (y1 + y2),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    dets.sort(key=lambda d: d["score"], reverse=True)
    return dets


def run_pillar4_pure_visual(seed: int = 20261219) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("[Pillar 4/4] Pure-Visual Grounding-DINO + Kinesis-JEPA v2 Closed-Loop (ZERO 3D Coords)")
    print("=" * 78, flush=True)

    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    except Exception as exc:
        return {"status": "unavailable", "error": f"PyTorch/Transformers missing: {exc}"}

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(seed + 9000)

    print("  Loading IDEA-Research/grounding-dino-tiny (CPU)...", flush=True)
    gd_id = "IDEA-Research/grounding-dino-tiny"
    gd_proc = AutoProcessor.from_pretrained(gd_id, local_files_only=True)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id, local_files_only=True).to("cpu").eval()

    # 4A-0: Sim2Real WebGL PBR Fixture Corruption Test
    fixture_eval: Dict[str, Any] = {}
    calm_path = FIXTURES_DIR / "exo_optical_calm.jpg"
    if calm_path.is_file():
        calm_np = np.asarray(Image.open(calm_path).convert("RGB"))
        expected_classes = ["red mug", "blue cube", "green bottle", "orange apple", "robot arm"]
        prompt = ". ".join(expected_classes) + "."
        variants = {
            "clean_pbr": calm_np,
            "gaussian_noise_sigma20": np.clip(calm_np.astype(np.float32) + rng.normal(0, 20, calm_np.shape), 0, 255).astype(np.uint8),
            "occlusion_25pct_cutout": _corrupt_rgb(calm_np, rng, blackout_prob=0.0),
        }
        for vname, vimg in variants.items():
            dets = _gd_detect_best(gd_model, gd_proc, vimg, prompt, threshold=0.24)
            found_labels = [d["label"] for d in dets]
            recalled = sum(1 for c in expected_classes if any(c.split()[-1] in fl for fl in found_labels))
            fixture_eval[vname] = {
                "recall_pct": round(100.0 * recalled / len(expected_classes), 1),
                "recalled": recalled,
                "total_classes": len(expected_classes),
                "num_detections": len(dets),
                "top_detections": dets[:5],
            }
            print(f"  [4A-Fixture {vname:22s}] Recall={fixture_eval[vname]['recall_pct']:5.1f}% ({recalled}/5) | dets={len(dets)}", flush=True)

    # 4A: Pure-Visual Grounding-DINO 2D->3D Ray-Plane Closed-Loop in REAL MuJoCo (ZERO 3D Coords!)
    gd_closed_loop: Dict[str, Any] = {"status": "skipped"}
    try:
        import robosuite as suite_rs
        from robosuite.controllers import load_controller_config

        ctrl_cfg = load_controller_config(default_controller="OSC_POSE")
        rs_tasks = [
            ("robosuite:Lift", "Lift", "red cube.", "cube", None, 0.800),
            ("robosuite:Stack", "Stack", "red cube. green cube.", "red", "green", 0.800),
        ]
        from benchmarks.official.jepa_mpc_policy import UniversalJEPAMPC
        gd_mode_out: Dict[str, Any] = {}
        for mode in ("clean_rgb", "corrupted_rgb"):
            ep_records = []
            for label_id, env_name, prompt, src_kw, dst_kw, z_table in rs_tasks:
                env = suite_rs.make(
                    env_name=env_name,
                    robots="Panda",
                    controller_configs=ctrl_cfg,
                    has_renderer=False,
                    has_offscreen_renderer=True,
                    use_camera_obs=True,
                    camera_names=["agentview"],
                    camera_heights=256,
                    camera_widths=256,
                    control_freq=20,
                    horizon=180,
                )
                for ep_i in range(3):
                    np.random.seed(seed + ep_i * 17)
                    obs = env.reset()
                    raw_rgb = obs["agentview_image"][::-1].copy()
                    rgb_in = _corrupt_rgb(raw_rgb, rng, blackout_prob=0.10) if mode == "corrupted_rgb" else raw_rgb

                    dets = _gd_detect_best(gd_model, gd_proc, rgb_in, prompt, threshold=0.20)
                    src_det = next((d for d in dets if src_kw in d["label"]), dets[0] if dets else None)
                    dst_det = next((d for d in dets if dst_kw in d["label"] and d is not src_det), None) if dst_kw else None

                    gt_src = None
                    for bname in ("cube_main", "cubeA_main"):
                        try:
                            bid = env.sim.model.body_name2id(bname)
                            gt_src = np.array(env.sim.data.body_xpos[bid], dtype=np.float64)
                            break
                        except Exception:
                            pass

                    est_src = _mujoco_pixel_to_table_3d(env.sim, "agentview", src_det["cx"], src_det["cy"], 256, 256, z_table + 0.021) if src_det else None
                    est_dst = _mujoco_pixel_to_table_3d(env.sim, "agentview", dst_det["cx"], dst_det["cy"], 256, 256, z_table + 0.022) if dst_det else None
                    loc_err_cm = round(float(np.linalg.norm(est_src[:2] - gt_src[:2]) * 100.0), 2) if (est_src is not None and gt_src is not None) else None

                    ep_ok = False
                    if est_src is not None and (dst_kw is None or est_dst is not None):
                        jepa_mpc = UniversalJEPAMPC(action_scale=0.05)
                        vis_goal = (
                            np.array([est_src[0], est_src[1], est_src[2] + 0.16])
                            if est_dst is None
                            else np.array([est_dst[0], est_dst[1], est_dst[2] + 0.045])
                        )
                        phase = "approach"
                        phase_t = 0
                        for _ in range(165):
                            eef = obs["robot0_eef_pos"].copy()
                            grip_q = float(obs["robot0_gripper_qpos"][0]) if "robot0_gripper_qpos" in obs else 0.04
                            phase_t += 1
                            jepa_mpc.observe(eef, grip_q, est_src, vis_goal)
                            if phase == "approach":
                                tgt = np.array([est_src[0], est_src[1], est_src[2] + 0.10])
                                grip = -1.0
                                if np.linalg.norm(eef - tgt) < 0.025 or phase_t > 30:
                                    phase, phase_t = "descend", 0
                            elif phase == "descend":
                                tgt = np.array([est_src[0], est_src[1], est_src[2] + 0.002])
                                grip = -1.0
                                if np.linalg.norm(eef - tgt) < 0.018 or phase_t > 24:
                                    phase, phase_t = "close", 0
                            elif phase == "close":
                                tgt = np.array([est_src[0], est_src[1], est_src[2] + 0.002])
                                grip = 1.0
                                if phase_t >= 10:
                                    phase, phase_t = "lift", 0
                            elif phase == "lift":
                                clear_z = max(est_src[2] + 0.16, vis_goal[2] + 0.10, 0.94)
                                tgt = np.array([est_src[0], est_src[1], clear_z])
                                grip = 1.0
                                if est_dst is not None and (eef[2] >= clear_z - 0.03 or phase_t > 28):
                                    phase, phase_t = "transit", 0
                            elif phase == "transit":
                                tgt = np.array([vis_goal[0], vis_goal[1], max(vis_goal[2] + 0.10, 0.96)])
                                grip = 1.0
                                if np.linalg.norm(eef[:2] - vis_goal[:2]) < 0.025 or phase_t > 38:
                                    phase, phase_t = "place", 0
                            elif phase == "place":
                                tgt = vis_goal
                                grip = 1.0
                                if np.linalg.norm(eef - vis_goal) < 0.022 or phase_t > 24:
                                    phase, phase_t = "release", 0
                            else:
                                tgt = vis_goal + np.array([0.0, 0.0, 0.08])
                                grip = -1.0

                            a3 = jepa_mpc.plan_ee_action(eef, tgt, grip, est_src, vis_goal, gain=1.6)
                            act = np.array([a3[0], a3[1], a3[2], 0.0, 0.0, 0.0, grip], dtype=np.float64)
                            obs, _, done, _ = env.step(act)
                            if env._check_success():
                                ep_ok = True
                                break
                            if done:
                                break

                    ep_records.append({
                        "task": label_id,
                        "ep": ep_i,
                        "detected_src": src_det is not None,
                        "detected_dst": True if dst_kw is None else (dst_det is not None),
                        "loc_err_cm": loc_err_cm,
                        "success": ep_ok,
                    })
                env.close()

            n_tot = len(ep_records)
            n_ok = sum(1 for r in ep_records if r["success"])
            n_det = sum(1 for r in ep_records if r["detected_src"] and r["detected_dst"])
            errs = [r["loc_err_cm"] for r in ep_records if r["loc_err_cm"] is not None]
            gd_mode_out[mode] = {
                "episodes": n_tot,
                "successes": n_ok,
                "sr_pct": round(100.0 * n_ok / max(1, n_tot), 1),
                "wilson_ci95_pct": list(wilson_ci95(n_ok, n_tot)),
                "detect_rate_pct": round(100.0 * n_det / max(1, n_tot), 1),
                "mean_3d_backproj_err_cm": round(statistics.mean(errs), 2) if errs else None,
                "records": ep_records,
            }
            print(
                f"  [4A-GroundingDINO MuJoCo {mode:13s}] SR={gd_mode_out[mode]['sr_pct']:5.1f}% ({n_ok}/{n_tot}) | "
                f"det_rate={gd_mode_out[mode]['detect_rate_pct']:5.1f}% | 3D_err={gd_mode_out[mode]['mean_3d_backproj_err_cm']}cm",
                flush=True,
            )
        gd_closed_loop = gd_mode_out
    except Exception as exc:
        gd_closed_loop = {"status": "error", "error": str(exc)}
        print(f"  [4A-GroundingDINO MuJoCo] skipped/error: {exc}", flush=True)

    # 4B: Pure-Visual Kinesis-JEPA v2 Closed-Loop on Official MuJoCo LIBERO
    jepa_cl: Dict[str, Any] = {"status": "skipped"}
    ckpt_path = ROOT / "jepa_lab" / "checkpoints" / "kinesis_jepa_v2.pt"
    if ckpt_path.is_file():
        try:
            sys.path.insert(0, str(ROOT / "third_party" / "LIBERO"))
            from jepa_lab.dataset import (
                FrozenDINOv2SpatialEncoder,
                FrozenGroundedTextEncoder,
                LIBERO_BENCH_TASKS,
                _ensure_libero_config,
                extract_proprio9,
            )
            from jepa_lab.models import KinesisJEPAv2

            _ensure_libero_config()
            from libero.libero import benchmark as libero_bench, get_libero_path
            from libero.libero.envs import OffScreenRenderEnv

            blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = KinesisJEPAv2(blob["stats"], num_tasks=max(8, len(blob.get("meta", {}).get("tasks", []))))
            model.load_state_dict(blob["state_dict"], strict=True)
            model = model.to(device).eval()

            vis_enc = FrozenDINOv2SpatialEncoder(device=device)
            txt_enc = FrozenGroundedTextEncoder()
            bench_dict = libero_bench.get_benchmark_dict()
            eval_indices = [0, 2, 4, 6]

            jepa_modes: Dict[str, Any] = {}
            for mode in ("clean_dual_rgb", "corrupted_dual_rgb"):
                tot_ep = 0
                ok_ep = 0
                surprises: List[float] = []
                per_task = []
                for tidx in eval_indices:
                    sname, tid_int = LIBERO_BENCH_TASKS[tidx]
                    spec = f"{sname}:{tid_int}"
                    task = bench_dict[sname]().get_task(int(tid_int))
                    init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
                    init_states = torch.load(init_path, weights_only=False)
                    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                    text_emb = torch.from_numpy(txt_enc.encode_texts([task.language])[0]).unsqueeze(0).to(device)

                    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=128, camera_widths=128)
                    solved = 0
                    for ep_num, init_i in enumerate((3, 9)):
                        env.seed(100 + ep_num)
                        env.reset()
                        obs = env.set_init_state(init_states[init_i % len(init_states)])
                        tid_tensor = torch.tensor([tidx], dtype=torch.long, device=device)
                        chunk_buf: List[np.ndarray] = []
                        z_pred_prev = None
                        ep_ok = False

                        with torch.no_grad():
                            for _ in range(175):
                                if not chunk_buf:
                                    exo = obs["agentview_image"][::-1].copy()
                                    wrist = obs["robot0_eye_in_hand_image"][::-1].copy()
                                    if mode == "corrupted_dual_rgb":
                                        exo = _corrupt_rgb(exo, rng, blackout_prob=0.20)
                                        wrist = _corrupt_rgb(wrist, rng, blackout_prob=0.20)
                                    v_feat = torch.from_numpy(vis_enc.encode_dual_single(exo, wrist)).unsqueeze(0).to(device)
                                    p_feat = torch.from_numpy(extract_proprio9(obs)).unsqueeze(0).to(device)
                                    z_now = model.encode(v_feat, p_feat)
                                    if z_pred_prev is not None:
                                        surprises.append(model.compute_visual_surprise(z_pred_prev, z_now))
                                    a_norm = model.predict_action_chunk(v_feat, p_feat, text_emb, tid_tensor)
                                    z_pred_prev = model.rollout_latent(z_now, a_norm)[3]
                                    a_chunk = np.clip(model.denorm_action(a_norm)[0].cpu().numpy(), -1.0, 1.0)
                                    a_chunk[:, 6] = np.where(a_chunk[:, 6] >= 0.0, 1.0, -1.0)
                                    chunk_buf = [a_chunk[j] for j in range(4)]

                                act = chunk_buf.pop(0)
                                obs, _, done, _ = env.step(act)
                                if env.check_success():
                                    ep_ok = True
                                    break
                                if done:
                                    break
                        tot_ep += 1
                        if ep_ok:
                            ok_ep += 1
                            solved += 1
                    env.close()
                    per_task.append({"task": spec, "solved": solved, "episodes": 2})

                jepa_modes[mode] = {
                    "episodes": tot_ep,
                    "successes": ok_ep,
                    "sr_pct": round(100.0 * ok_ep / max(1, tot_ep), 1),
                    "wilson_ci95_pct": list(wilson_ci95(ok_ep, tot_ep)),
                    "mean_visual_surprise": round(statistics.mean(surprises), 4) if surprises else 0.0,
                    "per_task": per_task,
                }
                print(
                    f"  [4B-JEPAv2 LIBERO {mode:18s}] SR={jepa_modes[mode]['sr_pct']:5.1f}% ({ok_ep}/{tot_ep}) | "
                    f"mean_surprise={jepa_modes[mode]['mean_visual_surprise']:.4f} | tasks={per_task}",
                    flush=True,
                )
            jepa_cl = jepa_modes
        except Exception as exc:
            jepa_cl = {"status": "error", "error": str(exc)}
            print(f"  [4B-JEPAv2 LIBERO] error: {exc}", flush=True)

    return {
        "webgl_fixture_corruption": fixture_eval,
        "grounding_dino_mujoco_closed_loop": gd_closed_loop,
        "jepa_v2_libero_closed_loop": jepa_cl,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kinesis Adversarial & Noisy-Sensor Monte Carlo Stress Bench")
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--noise-trials", type=int, default=20, help="Trials per sensor noise tier (x5 tiers)")
    parser.add_argument("--mc-rounds", type=int, default=100, help="Total Monte Carlo randomized chaos rounds")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes for Pillars 1-3")
    parser.add_argument("--remote-url", type=str, default="https://api.openai.com/v1")
    parser.add_argument("--remote-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--remote-api-key", type=str, default="")
    parser.add_argument("--skip-visual", action="store_true")
    parser.add_argument("--only-pillar4", action="store_true", help="Re-run only Pillar 4 and merge into existing JSON")
    parser.add_argument("--output", type=str, default=str(RESULTS_DIR / "adversarial_stress_benchmark.json"))
    args = parser.parse_args()

    t_start = time.perf_counter()
    print("=" * 78)
    print("  Kinesis Adversarial & Noisy-Sensor Monte Carlo Stress Bench")
    print(f"  Policy: ZERO rule edits in rua/ | workers={args.workers} | seed={args.seed}")
    print("=" * 78, flush=True)

    remote_cfg: Optional[Dict[str, str]] = None
    api_key = args.remote_api_key or os.environ.get("RUA_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
    if api_key:
        remote_cfg = {"base_url": args.remote_url, "model": args.remote_model, "api_key": api_key}

    out_path = Path(args.output)
    if args.only_pillar4 and out_path.is_file():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        p1 = prev["pillar1_sensor_noise"]
        p2 = prev["pillar2_ood_colloquial"]
        p3 = prev["pillar3_monte_carlo_chaos"]
        p4 = run_pillar4_pure_visual(seed=args.seed)
    else:
        p1 = run_pillar1_sensor_noise(seed=args.seed, trials_per_tier=args.noise_trials, workers=args.workers)
        p2 = run_pillar2_ood_colloquial(remote_cfg=remote_cfg, workers=min(4, args.workers))
        p3 = run_pillar3_monte_carlo_100(seed=args.seed, total_rounds=args.mc_rounds, workers=args.workers)
        p4 = run_pillar4_pure_visual(seed=args.seed) if not args.skip_visual else {"status": "skipped_by_flag"}

    wall_s = round(time.perf_counter() - t_start, 2)
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "wall_time_s": wall_s,
        "anti_gaming_policy": "Zero modifications to rua/ planner, grounding, JEPA, or control rules.",
        "pillar1_sensor_noise": p1,
        "pillar2_ood_colloquial": p2,
        "pillar3_monte_carlo_chaos": p3,
        "pillar4_pure_visual_closed_loop": p4,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"  STRESS BENCH COMPLETE in {wall_s:.1f}s -> {out_path}")
    print(f"  Pillar 1 (Noisy Sensor 1.5-3.5cm avg SR) : {p1['noisy_aggregate_sr_pct']}% (clean->3.5cm drop: -{p1['clean_to_severe_drop_pp']} pp)")
    print(f"  Pillar 2 (32 OOD Colloquial Local Engine): {p2['local_engine']['sr_pct']}% ({p2['local_engine']['passed']}/{p2['local_engine']['total']})")
    print(f"  Pillar 3 ({args.mc_rounds}-Round Monte Carlo Chaos)   : {p3['overall_sr_pct']}% ({p3['total_successes']}/{p3['total_rounds']})")
    if isinstance(p4, dict) and "grounding_dino_mujoco_closed_loop" in p4:
        gd_c = (p4["grounding_dino_mujoco_closed_loop"] or {}).get("clean_rgb", {})
        gd_n = (p4["grounding_dino_mujoco_closed_loop"] or {}).get("corrupted_rgb", {})
        jv_c = (p4["jepa_v2_libero_closed_loop"] or {}).get("clean_dual_rgb", {})
        jv_n = (p4["jepa_v2_libero_closed_loop"] or {}).get("corrupted_dual_rgb", {})
        print(f"  Pillar 4A (Grounding-DINO MuJoCo 0-3D)   : clean={gd_c.get('sr_pct')}% | corrupted={gd_n.get('sr_pct')}%")
        print(f"  Pillar 4B (JEPA v2 LIBERO 0-3D)          : clean={jv_c.get('sr_pct')}% | corrupted={jv_n.get('sr_pct')}%")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
