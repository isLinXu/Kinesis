#!/usr/bin/env python3
"""Kinesis Full Official Embodied Robotics Benchmark Runner.

Executes REAL third-party MuJoCo embodied benchmarks end-to-end:
  1. Farama Gymnasium-Robotics (FetchReach, FetchPush, FetchPickAndPlace, FetchSlide, FrankaKitchen-v1)
  2. Farama / Berkeley Meta-World (Full MT50 = 50 official tasks + MT10 subset)
  3. Stanford / NVIDIA robosuite (Franka Emika Panda: Lift, Stack, PickPlaceCan, Door)
  4. Official LIBERO (ALL 4 Suites = 40 official BDDL Franka Panda tasks: Spatial, Object, Goal, 10/Long)

Also streams real MuJoCo offscreen Dual-View RGB frames through Kinesis's real
`facebook/dinov2-small` Vision-JEPA encoder on Apple Silicon MPS.

Usage:
  .venv-bench/bin/python benchmarks/official/run_full_official_benchmarks.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

# Use CGL/GLFW offscreen backend cleanly on macOS Apple Silicon
os.environ.setdefault("MUJOCO_GL", "glfw")

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.official.suite_gymnasium_robotics import run_gymnasium_robotics_suite
from benchmarks.official.suite_libero import run_libero_suite
from benchmarks.official.suite_metaworld import run_metaworld_suite
from benchmarks.official.suite_robosuite import run_robosuite_suite
from rua.real_models import HAS_TORCH, RealModelHub


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full official embodied benchmarks on Kinesis")
    parser.add_argument("--fetch-eps", type=int, default=10, help="Episodes per Fetch task (default: 10)")
    parser.add_argument("--mt50-eps", type=int, default=3, help="Episodes per Meta-World MT50 task (default: 3)")
    parser.add_argument("--robosuite-eps", type=int, default=3, help="Episodes per robosuite Panda task (default: 3)")
    parser.add_argument("--libero-eps", type=int, default=1, help="Episodes per official LIBERO task (default: 1 x 40 tasks)")
    parser.add_argument("--suites", default="gym,metaworld,robosuite,libero", help="Comma-separated suites to run")
    args = parser.parse_args()

    selected = {s.strip().lower() for s in args.suites.split(",") if s.strip()}
    if "all" in selected:
        selected = {"gym", "metaworld", "robosuite", "libero"}
    out_dir = ROOT / "benchmarks" / "results"
    frame_dir = out_dir / "mujoco_frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("  Kinesis · FULL OFFICIAL EMBODIED ROBOTICS BENCHMARK SUITE")
    print("  Gymnasium-Robotics (5) + Meta-World MT50 (50) + robosuite (4) + LIBERO (40)")
    print("  = 99 Official MuJoCo Embodied Tasks")
    print("=" * 76, flush=True)

    t0 = time.perf_counter()
    model_hub = None
    if HAS_TORCH:
        model_hub = RealModelHub()
        st = model_hub.load_dinov2()
        print(f"Real Vision-JEPA Backbone Ready: {st['model_id']} on {st['device']} ({st['load_ms']} ms)", flush=True)

    results = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "dinov2_device": model_hub.device if model_hub else "none",
        },
        "suites": {},
    }

    if "gym" in selected:
        results["suites"]["gymnasium_robotics"] = run_gymnasium_robotics_suite(episodes_per_task=args.fetch_eps)

    if "metaworld" in selected:
        results["suites"]["metaworld_mt50"] = run_metaworld_suite(full_mt50=True, episodes_per_task=args.mt50_eps)

    if "robosuite" in selected:
        results["suites"]["robosuite_panda"] = run_robosuite_suite(
            episodes_per_task=args.robosuite_eps,
            model_hub=model_hub,
            save_dir=frame_dir,
        )

    if "libero" in selected:
        results["suites"]["libero_40"] = run_libero_suite(
            episodes_per_task=args.libero_eps,
            model_hub=model_hub,
            save_dir=frame_dir,
        )

    results["total_wall_s"] = round(time.perf_counter() - t0, 1)
    out_path = out_dir / "official_benchmarks.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 76)
    print(f"ALL OFFICIAL BENCHMARKS COMPLETED in {results['total_wall_s']}s")
    print(f"Results JSON: {out_path}")
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
