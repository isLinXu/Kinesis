#!/usr/bin/env python3
"""Stage 2 (Coder · GPU Vector Engine): Deterministic HTML5 Canvas/SVG Renderer for Code2Video v2.

Drives `tools/code2video/motion_studio.html` via headless Chrome Metal GPU (`window.__renderScene`)
at exact 1920x1080 @ 30fps, piping JPEG frames straight into FFmpeg H.264 (`image2pipe`) with zero
disk churn and razor-sharp CSS3/SVG/Canvas anti-aliasing.
"""

from __future__ import annotations

import base64
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import imageio_ffmpeg
from playwright.sync_api import sync_playwright

MOTION_HTML = Path(__file__).resolve().parent / "motion_studio.html"
CLIPS_DIR = Path(__file__).resolve().parent / "out" / "motion_clips"
KF_DIR = Path(__file__).resolve().parent / "out" / "v2_keyframes"
FPS = 30

# (scene_id, duration_sec, keyframe_time_sec)
MOTION_SCENES: List[Tuple[str, float, float]] = [
    ("hero", 6.5, 4.4),
    ("arch_flow", 8.5, 5.4),
    ("jepa_manifold", 10.0, 4.1),
    ("benchmarks_arena", 10.5, 5.8),
    ("outro", 6.5, 4.8),
]


def render_motion_scenes(keyframes_only: bool = False, crf: int = 18) -> Dict[str, str]:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    url = MOTION_HTML.resolve().as_uri()
    out_map: Dict[str, str] = {}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            headless=True,
            args=["--headless=new", "--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
        page.goto(url, wait_until="load")
        cdp = page.context.new_cdp_session(page)

        for scene_id, dur, t_kf in MOTION_SCENES:
            # Always capture crisp PNG keyframe for Visual Critic inspection
            page.evaluate("([id, t]) => window.__renderScene(id, t)", [scene_id, t_kf])
            kf_path = KF_DIR / f"m_{scene_id}.png"
            page.screenshot(path=str(kf_path))
            print(f"  [Motion-KF] {scene_id:18s} @ t={t_kf:.1f}s -> {kf_path.name}", flush=True)

            if keyframes_only:
                out_map[scene_id] = str(kf_path)
                continue

            out_mp4 = CLIPS_DIR / f"motion_{scene_id}.mp4"
            n_frames = int(round(dur * FPS))
            cmd = [
                ffmpeg, "-y",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(FPS), "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_mp4),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            t0 = time.perf_counter()

            try:
                for i in range(n_frames):
                    t_local = i / float(FPS)
                    page.evaluate("([id, t]) => window.__renderScene(id, t)", [scene_id, t_local])
                    shot = cdp.send("Page.captureScreenshot", {"format": "jpeg", "quality": 94})
                    proc.stdin.write(base64.b64decode(shot["data"]))
            finally:
                proc.stdin.close()
                err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                if proc.wait() != 0:
                    raise RuntimeError(f"FFmpeg motion encode failed ({scene_id}):\n{err[-800:]}")

            wall = time.perf_counter() - t0
            mb = out_mp4.stat().st_size / (1024 * 1024)
            print(f"  [Motion-MP4] {out_mp4.name:30s} | {n_frames:3d} frames in {wall:4.1f}s ({n_frames/max(0.1,wall):4.1f} fps) -> {mb:.2f} MB", flush=True)
            out_map[scene_id] = str(out_mp4)

        browser.close()
    return out_map


if __name__ == "__main__":
    kf_only = "--keyframes-only" in sys.argv
    render_motion_scenes(keyframes_only=kf_only)
