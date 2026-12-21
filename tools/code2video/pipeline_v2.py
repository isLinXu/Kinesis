#!/usr/bin/env python3
"""Kinesis Code2Video v2 Master Pipeline — Hybrid GPU Vector Animation + Live 3D Workbench Demo.

Combines:
  1. Real hardware-accelerated Chrome Metal WebGL2 recordings of the live Kinesis 3D Studio
     & 99-Task Online Benchmark Workbench (`record_workbench.py`)
  2. Deterministic GPU-rendered HTML5 Canvas & Animated SVG conceptual/mathematical motion
     scenes (`motion_studio.html` + `render_motion_scenes.py`)
  3. Broadcast voiceover narration (`Daniel`) + sidechain-ducked stereo ambient score (`voiceover_engine.py`)
  4. Seamless FFmpeg xfade editorial assembly -> BOTH:
       - `docs/assets/kinesis_demo.mp4`            (Flagship ~79s Hybrid Code2Video Showcase)
       - `docs/assets/kinesis_workbench_demo.mp4`  (Standalone ~46s Real Live Workbench Demo)
       - `docs/assets/kinesis_demo_poster.png`
       - `docs/assets/kinesis_workbench_poster.png`
       - `docs/assets/kinesis_demo_preview.gif`
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from .primitives import clamp01, ease_out_cubic, get_font, hex_rgb
from .record_workbench import CLIPS_DIR as WB_CLIPS_DIR, record_all_workbench_clips
from .render_motion_scenes import CLIPS_DIR as MOTION_CLIPS_DIR, render_motion_scenes
from .voiceover_engine import mix_narrated_soundtrack


ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "out"
HUD_DIR = OUT_DIR / "hud_clips"
ASSETS_DIR = ROOT / "docs" / "assets"
FPS = 30
XFADE = 0.45


def stamp_live_hud(
    in_mp4: Path,
    out_mp4: Path,
    chapter_tag: str,
    title: str,
    subtitle: str,
    accent_hex: str,
    max_duration: float,
    crf: int = 18,
) -> float:
    """Apply clean, minimal translucent lower-third + LIVE badge onto real workbench footage."""
    HUD_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(in_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open clip {in_mp4}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total_src, int(round(max_duration * FPS)))
    actual_dur = max_frames / float(FPS)

    # Pre-render static HUD overlay RGBA patches ONCE (blazingly fast per-frame alpha blend!)
    accent = hex_rgb(accent_hex)
    # 1) Bottom-left floating lower-third glass badge (auto-sized cleanly)
    tmp = Image.new("RGBA", (1200, 110), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp, "RGBA")
    f_tag = get_font("mono_bold", 14)
    f_tit = get_font("bold", 24)
    f_sub = get_font("medium", 16)
    w_tag = td.textbbox((0, 0), chapter_tag, font=f_tag)[2]
    w_tit = td.textbbox((0, 0), title, font=f_tit)[2]
    w_sub = td.textbbox((0, 0), subtitle, font=f_sub)[2]
    box_w = min(1120, max(w_tag, w_tit, w_sub) + 58)
    box_h = 94

    lt_img = Image.new("RGBA", (box_w, box_h), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lt_img, "RGBA")
    ld.rounded_rectangle((0, 0, box_w - 1, box_h - 1), radius=16, fill=(7, 12, 24, 218), outline=(accent[0], accent[1], accent[2], 195), width=2)
    ld.rounded_rectangle((12, 14, 17, box_h - 14), radius=3, fill=(accent[0], accent[1], accent[2], 245))
    ld.text((30, 12), chapter_tag, font=f_tag, fill=(accent[0], accent[1], accent[2], 255))
    ld.text((30, 32), title, font=f_tit, fill=(248, 250, 252, 255))
    ld.text((30, 64), subtitle, font=f_sub, fill=(148, 163, 184, 245))
    lt_arr = np.asarray(lt_img, dtype=np.float32)
    lt_bgr = lt_arr[:, :, [2, 1, 0]]
    lt_a = (lt_arr[:, :, 3:4] / 255.0)

    # 2) Top-right crisp LIVE RECORDING pill
    live_txt = "● LIVE RECORDING · 3D PBR WEBGL2"
    lw = td.textbbox((0, 0), live_txt, font=f_tag)[2] + 34
    lh = 34
    tr_img = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    trd = ImageDraw.Draw(tr_img, "RGBA")
    trd.rounded_rectangle((0, 0, lw - 1, lh - 1), radius=17, fill=(7, 12, 24, 215), outline=(251, 113, 133, 210), width=2)
    trd.text((16, 8), "●", font=f_tag, fill=(251, 113, 133, 255))
    trd.text((32, 8), "LIVE RECORDING · 3D PBR WEBGL2", font=f_tag, fill=(241, 245, 249, 250))
    tr_arr = np.asarray(tr_img, dtype=np.float32)
    tr_bgr = tr_arr[:, :, [2, 1, 0]]
    tr_a = (tr_arr[:, :, 3:4] / 255.0)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24", "-s", "1920x1080", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    x_lt, y_lt = 34, 1080 - box_h - 26
    x_tr, y_tr = 1920 - lw - 28, 18

    try:
        for f_idx in range(max_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if frame.shape[1] != 1920 or frame.shape[0] != 1080:
                frame = cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_CUBIC)
            t = f_idx / float(FPS)
            # Smooth fade-in (0.2..0.75s) and fade-out (last 0.55s) of lower-third
            k_in = ease_out_cubic(t, 0.2, 0.75)
            k_out = 1.0 - ease_out_cubic(t, max(0.8, actual_dur - 0.55), actual_dur)
            alpha_scale = clamp01(k_in * k_out)

            # Composite lower-third
            if alpha_scale > 0.01:
                roi = frame[y_lt : y_lt + box_h, x_lt : x_lt + box_w].astype(np.float32)
                a = lt_a * alpha_scale
                frame[y_lt : y_lt + box_h, x_lt : x_lt + box_w] = np.clip(roi * (1.0 - a) + lt_bgr * a, 0, 255).astype(np.uint8)

            # Composite top-right LIVE badge (gentle pulse)
            pulse = 0.88 + 0.12 * math.sin(t * 5.0)
            roi2 = frame[y_tr : y_tr + lh, x_tr : x_tr + lw].astype(np.float32)
            a2 = tr_a * pulse
            frame[y_tr : y_tr + lh, x_tr : x_tr + lw] = np.clip(roi2 * (1.0 - a2) + tr_bgr * a2, 0, 255).astype(np.uint8)

            proc.stdin.write(frame.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        if proc.wait() != 0:
            raise RuntimeError(f"HUD stamp failed for {out_mp4.name}:\n{err[-800:]}")
    return actual_dur


def assemble_xfade_video(
    clips: List[Tuple[Path, float]],
    audio_wav: Path,
    out_mp4: Path,
    crf: int = 20,
) -> float:
    """Concatenate 1080p 30fps clips with smooth 0.45s FFmpeg xfade cross-dissolves + AAC stereo audio."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    inputs: List[str] = []
    for p, _ in clips:
        inputs.extend(["-i", str(p)])
    inputs.extend(["-i", str(audio_wav)])

    filters: List[str] = []
    n = len(clips)
    for i in range(n):
        filters.append(f"[{i}:v]fps={FPS},format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v{i}]")

    cur_label = "v0"
    offset = clips[0][1] - XFADE
    for i in range(1, n):
        out_label = "vout" if i == n - 1 else f"x{i}"
        filters.append(
            f"[{cur_label}][v{i}]xfade=transition=fade:duration={XFADE:.2f}:offset={max(0.1, offset):.3f}[{out_label}]"
        )
        cur_label = out_label
        if i < n - 1:
            offset += clips[i][1] - XFADE

    total_dur = sum(d for _, d in clips) - XFADE * (n - 1)
    audio_idx = n
    cmd = [
        ffmpeg, "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", f"[{cur_label}]",
        "-map", f"{audio_idx}:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg xfade assembly failed ({out_mp4.name}):\n{res.stderr[-1200:]}")
    return total_dur


def extract_poster_and_gif(flagship_mp4: Path, workbench_mp4: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    # 1) Flagship poster (crisp Hero peak frame @ 4.5s)
    subprocess.run(
        [ffmpeg, "-y", "-ss", "4.5", "-i", str(flagship_mp4), "-frames:v", "1", str(ASSETS_DIR / "kinesis_demo_poster.png")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # 2) Workbench poster (crisp Live 3D Studio frame @ 3.2s)
    subprocess.run(
        [ffmpeg, "-y", "-ss", "3.2", "-i", str(workbench_mp4), "-frames:v", "1", str(ASSETS_DIR / "kinesis_workbench_poster.png")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # 3) High-impact animated README Teaser GIF sampling BOTH Code2Video animations & LIVE 3D robots!
    gif_path = ASSETS_DIR / "kinesis_demo_preview.gif"
    pal_path = OUT_DIR / "v2_gif_palette.png"
    select_expr = (
        "between(t,2.2,4.0)+"     # Hero kinetic reveal
        "between(t,8.8,11.6)+"    # Live 3D Studio Voice Barge-In moving arm!
        "between(t,19.8,21.8)+"   # Animated SVG Architecture + E-Stop pulse
        "between(t,27.0,30.0)+"   # Live 3D JEPA Obstacle Avoidance!
        "between(t,37.0,39.5)+"   # Animated JEPA Manifold + Blackout Coasting
        "between(t,48.0,52.0)+"   # Live 3D Microduck 4 colors + Unitree Go2 climbing stairs!
        "between(t,60.0,62.5)"    # Live /#benchmarks MuJoCo playback
    )
    vf = f"select='{select_expr}',setpts=N/FRAME_RATE/TB,fps=9,scale=760:-1:flags=lanczos"
    subprocess.run(
        [ffmpeg, "-y", "-i", str(flagship_mp4), "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff", str(pal_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [ffmpeg, "-y", "-i", str(flagship_mp4), "-i", str(pal_path), "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3", str(gif_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print(f"[GIF] Saved dynamic README teaser -> {gif_path.name} ({gif_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)


def run_pipeline_v2(skip_record: bool = False, skip_motion: bool = False, crf: int = 20) -> Dict[str, object]:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    HUD_DIR.mkdir(parents=True, exist_ok=True)

    if not skip_record:
        print("=== [1/4] Recording Live 3D Studio & Benchmark Workbench (Chrome Metal WebGL2) ===", flush=True)
        record_all_workbench_clips()

    if not skip_motion:
        print("=== [2/4] Rendering GPU HTML5 Canvas & SVG Code2Video Scenes ===", flush=True)
        render_motion_scenes(keyframes_only=False, crf=18)

    print("=== [3/4] Applying Minimal Editorial HUD to Live Workbench Footage ===", flush=True)
    d_w1 = stamp_live_hud(
        WB_CLIPS_DIR / "clip_w1_barge_in.mp4",
        HUD_DIR / "hud_w1_barge_in.mp4",
        "LIVE WORKBENCH · FULL-DUPLEX VOICE BARGE-IN",
        "Mid-Motion Voice Redirect & Dual-View Cameras",
        "Real-time Franka 7-DOF replanning + live Exo ZED 2i & Wrist RealSense D435i feeds",
        "#38BDF8",
        max_duration=10.5,
    )
    d_w2 = stamp_live_hud(
        WB_CLIPS_DIR / "clip_w2_jepa_obstacle.mp4",
        HUD_DIR / "hud_w2_jepa_obstacle.mp4",
        "LIVE WORKBENCH · JEPA MPC OBSTACLE AVOIDANCE",
        "Dynamic Obstacle Dodging & Surprise Recovery",
        "Live JEPA Surprise waveform spike + 25 Hz SE(3) CEM MPC trajectory bending in 3D",
        "#A78BFA",
        max_duration=10.5,
    )
    d_w3 = stamp_live_hud(
        WB_CLIPS_DIR / "clip_w3_multi_embodiment_terrains.mp4",
        HUD_DIR / "hud_w3_multi_embodiment_terrains.mp4",
        "LIVE WORKBENCH · 4-CHANNEL BUS × 6 PHYSICS TERRAINS",
        "5-Finger DexHand · Microduck 4 Colorways · Unitree Go2 Stairs",
        "Simultaneous multi-embodiment control & live analytical heightfield switching h(x, y)",
        "#F59E0B",
        max_duration=13.5,
    )
    d_w4 = stamp_live_hud(
        WB_CLIPS_DIR / "clip_w4_benchmark_workbench.mp4",
        HUD_DIR / "hud_w4_benchmark_workbench.mp4",
        "LIVE WORKBENCH · /#benchmarks VERIFICATION LAB",
        "99-Task Official MuJoCo Trajectory & Dual-View Replay",
        "Interactive browser replay of official LIBERO & robosuite rollouts with 3D EEF paths",
        "#10B981",
        max_duration=7.5,
    )

    print("=== [4/4] Synthesizing Broadcast Voiceover + Assembling Final HD MP4s ===", flush=True)

    # ---- A. Flagship Hybrid Code2Video + Live Workbench Showcase ----
    flagship_clips = [
        (MOTION_CLIPS_DIR / "motion_hero.mp4", 6.5),
        (HUD_DIR / "hud_w1_barge_in.mp4", d_w1),
        (MOTION_CLIPS_DIR / "motion_arch_flow.mp4", 8.5),
        (HUD_DIR / "hud_w2_jepa_obstacle.mp4", d_w2),
        (MOTION_CLIPS_DIR / "motion_jepa_manifold.mp4", 10.0),
        (HUD_DIR / "hud_w3_multi_embodiment_terrains.mp4", d_w3),
        (HUD_DIR / "hud_w4_benchmark_workbench.mp4", d_w4),
        (MOTION_CLIPS_DIR / "motion_benchmarks_arena.mp4", 10.5),
        (MOTION_CLIPS_DIR / "motion_outro.mp4", 6.5),
    ]
    # Compute exact start timestamp of each act for synced narration + chapter markers!
    chapters: List[Dict[str, object]] = []
    cur = 0.0
    ch_meta = [
        ("01", "Overview & Kinetic Intro", "#38BDF8"),
        ("02", "Live Studio: Voice Barge-In", "#38BDF8"),
        ("03", "4-Layer Signal Architecture", "#818CF8"),
        ("04", "Live Studio: JEPA Obstacle Avoidance", "#A78BFA"),
        ("05", "JEPA v2 Manifold & Blackout Shield", "#A78BFA"),
        ("06", "Live Studio: 4 Embodiments & 6 Terrains", "#F59E0B"),
        ("07", "Live Lab: 99-Task MuJoCo Replay", "#10B981"),
        ("08", "Benchmarks & DeepSeek V4.1 Fusion", "#10B981"),
        ("09", "One-Command Open-Source Deploy", "#38BDF8"),
    ]
    for idx, ((p, dur), (num, cname, accent)) in enumerate(zip(flagship_clips, ch_meta)):
        chapters.append({
            "index": idx + 1,
            "num": num,
            "name": cname,
            "start_sec": round(cur, 2),
            "duration": round(dur, 2),
            "end_sec": round(cur + dur, 2),
            "accent_hex": accent,
            "chime_offsets": [1.0, min(dur - 1.0, 3.8)],
        })
        cur += dur - (XFADE if idx < len(flagship_clips) - 1 else 0.0)

    c = lambda i: float(chapters[i]["start_sec"])
    flagship_narration = [
        (c(0) + 0.5, "Meet Kinesis. An open-source, real-time full-duplex world-model robot-using agent."),
        (c(1) + 0.7, "Watch the live three-D studio in action. As the Franka arm reaches for the mug, a mid-motion voice barge-in redirects it smoothly to the bottle, with synchronized dual-view cameras."),
        (c(2) + 0.7, "Under the hood, four closed-loop layers connect eighty-millisecond voice streaming, DeepSeek V four point one multimodal reasoning, two-hundred-forty-six hertz JEPA MPC, and a sub-twenty millisecond hardware E-Stop bypass."),
        (c(3) + 0.7, "When a dynamic obstacle drops right across the workspace, visual surprise spikes immediately, and receding-horizon JEPA MPC bends the trajectory cleanly around it."),
        (c(4) + 0.7, "Unlike Roll-JEPA without EMA, Kinesis JEPA v2 preserves a full-rank latent manifold and bridges twenty-percent camera blackouts via latent coasting with zero performance drop."),
        (c(5) + 0.7, "A unified four-channel hardware bus coordinates a five-finger dexterous hand, Pollen and NVIDIA Microduck across four official colorways, and a twelve-DOF Unitree Go2 climbing stairs across six real-world physics terrains."),
        (c(6) + 0.7, "Inside the browser benchmark workbench, all ninety-nine official MuJoCo tasks can be executed and replayed frame by frame in three-D."),
        (c(7) + 0.7, "Verified end-to-end: ninety-nine out of ninety-nine MuJoCo tasks solved, zero safety violations across one hundred chaos rounds, and two point five times higher OOD reasoning with DeepSeek V four point one."),
        (c(8) + 0.7, "Clone Kinesis and launch the complete local runtime in one command. Apache two point zero."),
    ]
    flagship_wav = OUT_DIR / "flagship_narrated.wav"
    mix_narrated_soundtrack(chapters, flagship_narration, flagship_wav, seed=2026)

    flagship_mp4 = ASSETS_DIR / "kinesis_demo.mp4"
    tot_flagship = assemble_xfade_video(flagship_clips, flagship_wav, flagship_mp4, crf=crf)
    print(f"[Flagship] Saved -> {flagship_mp4.name} ({tot_flagship:.1f}s, {flagship_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    # ---- B. Standalone Real Recorded Live Workbench Demo ----
    wb_clips = [
        (HUD_DIR / "hud_w1_barge_in.mp4", d_w1),
        (HUD_DIR / "hud_w2_jepa_obstacle.mp4", d_w2),
        (HUD_DIR / "hud_w3_multi_embodiment_terrains.mp4", d_w3),
        (HUD_DIR / "hud_w4_benchmark_workbench.mp4", d_w4),
    ]
    wb_chapters: List[Dict[str, object]] = []
    wcur = 0.0
    for idx, (_, dur) in enumerate(wb_clips):
        wb_chapters.append({
            "start_sec": round(wcur, 2),
            "duration": round(dur, 2),
            "end_sec": round(wcur + dur, 2),
            "chime_offsets": [0.8],
        })
        wcur += dur - (XFADE if idx < len(wb_clips) - 1 else 0.0)
    wc = lambda i: float(wb_chapters[i]["start_sec"])
    wb_narration = [
        (wc(0) + 0.5, "Live Kinesis Studio walkthrough. Full-duplex mid-motion voice barge-in redirects the Franka arm smoothly while both Exo and Wrist cameras track live."),
        (wc(1) + 0.5, "Next, physical disturbance injection: JEPA detects the surprise spike and replans a collision-free three-D arc around the oscillating obstacle."),
        (wc(2) + 0.5, "Now driving all four hardware channels live: five-finger dexterous hand gestures, Microduck greeting across all four official colorways, and Unitree Go2 climbing stairs across six physics terrains."),
        (wc(3) + 0.5, "Finally, the online MuJoCo verification workbench replaying dual-view LIBERO rollouts and synchronized three-D end-effector trajectories right in the browser."),
    ]
    wb_wav = OUT_DIR / "workbench_narrated.wav"
    mix_narrated_soundtrack(wb_chapters, wb_narration, wb_wav, seed=2027)
    wb_mp4 = ASSETS_DIR / "kinesis_workbench_demo.mp4"
    tot_wb = assemble_xfade_video(wb_clips, wb_wav, wb_mp4, crf=crf)
    print(f"[Workbench] Saved -> {wb_mp4.name} ({tot_wb:.1f}s, {wb_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    extract_poster_and_gif(flagship_mp4, wb_mp4)

    summary = {
        "flagship_mp4": str(flagship_mp4),
        "flagship_duration_sec": round(tot_flagship, 2),
        "flagship_size_mb": round(flagship_mp4.stat().st_size / (1024 * 1024), 2),
        "flagship_chapters": chapters,
        "workbench_mp4": str(wb_mp4),
        "workbench_duration_sec": round(tot_wb, 2),
        "workbench_size_mb": round(wb_mp4.stat().st_size / (1024 * 1024), 2),
        "workbench_chapters": wb_chapters,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (Path(__file__).resolve().parent / "storyboard_v2.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Code2Video v2] Complete in {summary['wall_sec']}s! Chapters saved -> storyboard_v2.json", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Kinesis Code2Video v2 Hybrid Pipeline")
    ap.add_argument("--skip-record", action="store_true")
    ap.add_argument("--skip-motion", action="store_true")
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()
    run_pipeline_v2(skip_record=args.skip_record, skip_motion=args.skip_motion, crf=args.crf)
