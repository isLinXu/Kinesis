"""Stage 1 (Planner): Structured Temporal Storyboard for the Kinesis Code2Video Demo.

Defines exact chapter timings, verified quantitative metrics, visual asset bindings,
and subtitle callouts so the Coder and Visual Critic operate on a single source of truth.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 30
TRANSITION_SEC = 0.45


@dataclass(frozen=True)
class SceneSpec:
    scene_id: str
    index: int
    chapter: str
    title: str
    subtitle: str
    duration: float
    accent_hex: str
    assets: List[str] = field(default_factory=list)
    keyframe_frac: float = 0.68
    chime_offsets: List[float] = field(default_factory=list)


STORYBOARD: List[SceneSpec] = [
    SceneSpec(
        scene_id="s01_hero",
        index=1,
        chapter="01 · OVERVIEW",
        title="Kinesis",
        subtitle="Real-Time Full-Duplex World-Model Robot-Using Agent (RUA)",
        duration=7.0,
        accent_hex="#38BDF8",
        assets=["studio_overview.png"],
        keyframe_frac=0.72,
        chime_offsets=[1.2, 2.5, 3.6],
    ),
    SceneSpec(
        scene_id="s02_architecture",
        index=2,
        chapter="02 · ARCHITECTURE",
        title="4-Layer Closed-Loop RUA Architecture",
        subtitle="From 80 ms predictive voice streaming to 246 Hz world-model MPC and 4-channel HIL",
        duration=8.0,
        accent_hex="#818CF8",
        assets=["system_architecture.png"],
        keyframe_frac=0.72,
        chime_offsets=[1.4, 3.0, 4.6, 6.2],
    ),
    SceneSpec(
        scene_id="s03_voice_duplex",
        index=3,
        chapter="03 · OMNI FULL-DUPLEX",
        title="Sub-20 ms Voice Barge-In & Negation Guard",
        subtitle="Earlybird-29M 4-bit + Faster-Whisper + Adaptive VAD — 25/26 (96.2%) verified live over /ws",
        duration=8.0,
        accent_hex="#34D399",
        assets=[],
        keyframe_frac=0.74,
        chime_offsets=[1.6, 3.8, 5.8],
    ),
    SceneSpec(
        scene_id="s04_jepa_v2",
        index=4,
        chapter="04 · WORLD MODEL",
        title="Kinesis-JEPA v2: Non-Collapsing & Blackout-Resilient",
        subtitle="EMA + VICReg + Roll-BPTT 4x4 + ZT-CTA — 246.3 Hz MPS, 0.9976 Surprise AUC, 0.0 pp drop under corruption",
        duration=9.0,
        accent_hex="#A78BFA",
        assets=["libero_libero_spatial_exo.png", "libero_libero_spatial_wrist.png", "libero_libero_object_exo.png", "libero_libero_object_wrist.png"],
        keyframe_frac=0.76,
        chime_offsets=[1.5, 4.0, 6.4],
    ),
    SceneSpec(
        scene_id="s05_multi_embodiment",
        index=5,
        chapter="05 · MULTI-EMBODIMENT",
        title="4-Channel Synchronized Hardware Bus",
        subtitle="Franka 7-DOF Arm · 5-Finger DexHand · Pollen/NVIDIA Microduck (15-DOF) · Unitree Go2 (12-DOF)",
        duration=9.0,
        accent_hex="#F59E0B",
        assets=["dexhand_microduck_closeup.png", "unitree_go2_hero.png", "microduck_4colorways.png"],
        keyframe_frac=0.70,
        chime_offsets=[1.2, 3.4, 5.8],
    ),
    SceneSpec(
        scene_id="s06_terrains",
        index=6,
        chapter="06 · SIM2REAL WORLDS",
        title="6 Analytically Synchronized Physics Terrains",
        subtitle="Shared terrain heightfield h(x, y) & friction across locomotion, manipulation, and PBR rendering",
        duration=7.0,
        accent_hex="#0EA5E9",
        assets=["terrains_6worlds.png"],
        keyframe_frac=0.65,
        chime_offsets=[1.2, 3.2, 5.2],
    ),
    SceneSpec(
        scene_id="s07_benchmarks",
        index=7,
        chapter="07 · VERIFICATION",
        title="99/99 Official MuJoCo & Adversarial Stress Bench",
        subtitle="Zero-shot 96.8% across 247 MuJoCo episodes + 0.0% safety violations in 100-round chaos stress",
        duration=9.5,
        accent_hex="#10B981",
        assets=["benchmark_workbench.png", "mujoco_dualview_collage.png"],
        keyframe_frac=0.78,
        chime_offsets=[1.5, 4.2, 6.8],
    ),
    SceneSpec(
        scene_id="s08_outro",
        index=8,
        chapter="08 · OPEN SOURCE",
        title="Deploy Kinesis Locally in One Command",
        subtitle="Zero cloud API keys · 5/5 on-device foundation models · Apache 2.0",
        duration=6.5,
        accent_hex="#38BDF8",
        assets=[],
        keyframe_frac=0.68,
        chime_offsets=[1.0, 2.8],
    ),
]


def compute_timeline(specs: List[SceneSpec] = STORYBOARD) -> List[Dict[str, object]]:
    """Compute exact start/end timestamps (accounting for smooth cross-dissolve overlaps)."""
    timeline: List[Dict[str, object]] = []
    cursor = 0.0
    for idx, s in enumerate(specs):
        start = cursor
        end = start + s.duration
        timeline.append(
            {
                **asdict(s),
                "start_sec": round(start, 3),
                "end_sec": round(end, 3),
                "start_frame": int(round(start * VIDEO_FPS)),
                "end_frame": int(round(end * VIDEO_FPS)),
            }
        )
        # Next scene overlaps by TRANSITION_SEC for clean cross-dissolve
        cursor = end - (TRANSITION_SEC if idx < len(specs) - 1 else 0.0)
    return timeline


def total_duration_sec(specs: List[SceneSpec] = STORYBOARD) -> float:
    tl = compute_timeline(specs)
    return float(tl[-1]["end_sec"])


def export_storyboard_json(out_path: Path) -> Dict[str, object]:
    tl = compute_timeline(STORYBOARD)
    payload = {
        "framework": "Kinesis Code2Video (Planner -> Coder -> Visual Critic)",
        "resolution": [VIDEO_WIDTH, VIDEO_HEIGHT],
        "fps": VIDEO_FPS,
        "transition_sec": TRANSITION_SEC,
        "total_duration_sec": tl[-1]["end_sec"],
        "total_frames": int(round(tl[-1]["end_sec"] * VIDEO_FPS)),
        "scenes": tl,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload
