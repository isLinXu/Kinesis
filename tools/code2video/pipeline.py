#!/usr/bin/env python3
"""Kinesis Code2Video End-to-End Pipeline (Planner -> Coder -> Visual Critic).

Usage:
  # Fast Stage-3 visual critic check (renders all 8 keyframes + contact sheet in ~2s)
  python3 -m tools.code2video.pipeline --keyframes-only

  # Full production render (1920x1080 @ 30fps H.264 MP4 + Poster + README Teaser GIF + Critic)
  python3 -m tools.code2video.pipeline
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from .audio_engine import render_soundtrack
from .critic import render_frame_at, run_visual_critic
from .storyboard import (
    STORYBOARD,
    VIDEO_FPS,
    VIDEO_HEIGHT,
    VIDEO_WIDTH,
    compute_timeline,
    export_storyboard_json,
    total_duration_sec,
)


ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "out"
ASSETS_DIR = ROOT / "docs" / "assets"


def render_mp4_and_gif(crf: int = 20, make_gif: bool = True) -> None:
    t0 = time.perf_counter()
    timeline = compute_timeline(STORYBOARD)
    tot_sec = total_duration_sec(STORYBOARD)
    n_frames = int(round(tot_sec * VIDEO_FPS))

    storyboard_path = Path(__file__).resolve().parent / "storyboard.json"
    export_storyboard_json(storyboard_path)
    print(f"[Planner] Exported {storyboard_path.name} ({len(STORYBOARD)} scenes, {tot_sec:.2f}s, {n_frames} frames @ {VIDEO_FPS}fps)", flush=True)

    # Synthesize stereo soundtrack
    wav_path = OUT_DIR / "soundtrack.wav"
    render_soundtrack(timeline, wav_path)
    print(f"[Audio]   Synthesized stereo score -> {wav_path.name}", flush=True)

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = ASSETS_DIR / "kinesis_demo.mp4"
    poster_path = ASSETS_DIR / "kinesis_demo_poster.png"

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-r", str(VIDEO_FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(mp4_path),
    ]
    print(f"[Coder]   Streaming {n_frames} frames (1920x1080) to FFmpeg H.264...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    poster_frame_idx = int(round((float(timeline[0]["start_sec"]) + float(timeline[0]["duration"]) * 0.74) * VIDEO_FPS))

    try:
        for f_idx in range(n_frames):
            t_g = f_idx / float(VIDEO_FPS)
            frame = render_frame_at(t_g, timeline, tot_sec)
            if f_idx == poster_frame_idx:
                frame.save(poster_path, optimize=True)
            proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            if (f_idx + 1) % 300 == 0 or f_idx == n_frames - 1:
                elapsed = time.perf_counter() - t0
                fps_eff = (f_idx + 1) / max(1e-3, elapsed)
                print(f"  [Render] {f_idx + 1:4d}/{n_frames} frames ({100.0 * (f_idx + 1) / n_frames:5.1f}%) | {fps_eff:5.1f} fps | wall={elapsed:.1f}s", flush=True)
    finally:
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}):\n{stderr_out[-1200:]}")

    mp4_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"[Coder]   Saved HD MP4 -> {mp4_path} ({mp4_mb:.2f} MB) + Poster -> {poster_path.name}", flush=True)

    # Generate compact animated highlight GIF for GitHub README preview (~2-3 MB)
    if make_gif:
        gif_path = ASSETS_DIR / "kinesis_demo_preview.gif"
        palette_path = OUT_DIR / "gif_palette.png"
        # Build a snappy 12-second highlight reel sampling peak moments across scenes 1,2,3,4,5,6,7
        # using select/setpts on the finished MP4 so zero re-rendering is needed!
        select_expr = (
            "between(t,2.0,3.8)+"
            "between(t,10.2,11.8)+"
            "between(t,18.8,20.4)+"
            "between(t,27.0,28.8)+"
            "between(t,35.5,37.2)+"
            "between(t,43.0,44.6)+"
            "between(t,52.2,54.2)"
        )
        vf_base = f"select='{select_expr}',setpts=N/FRAME_RATE/TB,fps=8,scale=760:-1:flags=lanczos"
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(mp4_path), "-vf", f"{vf_base},palettegen=max_colors=128:stats_mode=diff", str(palette_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-i", str(mp4_path),
                "-i", str(palette_path),
                "-lavfi", f"{vf_base}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                str(gif_path),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        gif_mb = gif_path.stat().st_size / (1024 * 1024)
        print(f"[Coder]   Saved README Teaser GIF -> {gif_path} ({gif_mb:.2f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kinesis Code2Video Generator")
    parser.add_argument("--keyframes-only", action="store_true", help="Render only Stage-3 Critic keyframes & contact sheet")
    parser.add_argument("--crf", type=int, default=20, help="H.264 CRF quality (lower=higher quality, default 20)")
    parser.add_argument("--no-gif", action="store_true", help="Skip README teaser GIF generation")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_storyboard_json(Path(__file__).resolve().parent / "storyboard.json")

    print("[Critic]  Extracting 8 scene keyframes & running quantitative visual QA...", flush=True)
    report = run_visual_critic(OUT_DIR)
    print(f"[Critic]  Passed {report['passed']}/{report['total_scenes']} scenes | Contact Sheet -> {report['contact_sheet']}", flush=True)

    if not args.keyframes_only:
        render_mp4_and_gif(crf=args.crf, make_gif=not args.no_gif)


if __name__ == "__main__":
    main()
