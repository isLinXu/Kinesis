#!/usr/bin/env python3
"""Kinesis Code2Video v2 — Hybrid GPU Motion Graphics + Live Recorded 3D Workbench Pipeline.

Combines:
  1. Real recorded Apple M3 Max Metal WebGL2 live 3D Studio & Online Benchmark Lab clips
     (from `record_workbench.py`) with clean broadcast lower-third overlays.
  2. True GPU-rendered HTML5 Canvas + Animated SVG Code2Video motion scenes
     (`motion_stage.html` driven deterministically at 1920x1080 @ 30fps in Chrome Metal).
  3. Synchronized keynote voiceover narration (macOS `Daniel`) sidechain-ducked over
     our custom 48 kHz stereo ambient electronic score (`audio_engine.py`).
  4. Seamless FFmpeg `xfade` assembly -> `docs/assets/kinesis_demo.mp4`,
     `docs/assets/kinesis_workbench_demo.mp4`, `docs/assets/kinesis_demo_poster.png`,
     and `docs/assets/kinesis_demo_preview.gif`.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.code2video.audio_engine import SR, render_soundtrack
from tools.code2video.primitives import get_font, hex_rgb


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "out"
CLIPS_DIR = OUT_DIR / "clips"
V2_DIR = OUT_DIR / "v2_segments"
KF_DIR = OUT_DIR / "v2_keyframes"
ASSETS_DIR = ROOT / "docs" / "assets"

W, H, FPS = 1920, 1080, 30
XFADE_SEC = 0.45


@dataclass(frozen=True)
class ActSpec:
    act_id: str
    kind: str  # "motion" | "live"
    source: str  # sceneId in motion_stage.html OR clip filename in CLIPS_DIR
    duration: float
    chapter_label: str
    overlay_badge: str
    overlay_title: str
    accent_hex: str
    narration: str


ACTS: List[ActSpec] = [
    ActSpec(
        act_id="01_opening",
        kind="motion",
        source="act1_opening",
        duration=7.5,
        chapter_label="01 · Overview",
        overlay_badge="",
        overlay_title="",
        accent_hex="#38BDF8",
        narration="Meet Kinesis: an open-source, real-time full-duplex world-model robot-using agent built for continuous physical control and Sim to Real deployment.",
    ),
    ActSpec(
        act_id="02_live_bargein",
        kind="live",
        source="clip_01_bargein_jepa.mp4",
        duration=13.0,
        chapter_label="02 · Live Studio: Barge-In & JEPA",
        overlay_badge="LIVE RECORDED 3D STUDIO · DEMO 01",
        overlay_title="Real-Time Voice Barge-In & JEPA Dynamic Obstacle Avoidance",
        accent_hex="#38BDF8",
        narration="Here is the live 3D studio in action. Even when a dynamic obstacle appears and the user interrupts mid-motion to switch targets, Kinesis replans collision-free trajectories in real time across dual camera views.",
    ),
    ActSpec(
        act_id="03_arch_voice",
        kind="motion",
        source="act3_arch_voice",
        duration=10.5,
        chapter_label="03 · Architecture & Voice Duplex",
        overlay_badge="",
        overlay_title="",
        accent_hex="#818CF8",
        narration="Four decoupled layers connect eighty-millisecond predictive speech streaming and DeepSeek multimodal vision to fifty-hertz hardware control — with sub-millisecond voice barge-in cancellation and negation protection.",
    ),
    ActSpec(
        act_id="04_live_embodiments",
        kind="live",
        source="clip_02_embodiments.mp4",
        duration=10.5,
        chapter_label="04 · Live Studio: 4-Ch Hardware",
        overlay_badge="LIVE RECORDED 3D STUDIO · DEMO 02",
        overlay_title="Zero-Clipping 5-Finger DexHand · Microduck (4 Colorways) · Unitree Go2",
        accent_hex="#F59E0B",
        narration="A single four-channel bus coordinates a Franka arm, a zero-clipping five-finger dexterous hand, Pollen and NVIDIA's fifteen-DOF Microduck across all four official colorways, and a twelve-DOF Unitree Go2 quadruped.",
    ),
    ActSpec(
        act_id="05_live_terrains",
        kind="live",
        source="clip_03_terrains.mp4",
        duration=8.5,
        chapter_label="05 · Live Studio: 6 Terrains",
        overlay_badge="LIVE RECORDED 3D STUDIO · DEMO 03",
        overlay_title="6 Analytically Synchronized Real-World Physics Terrains h(x, y)",
        accent_hex="#0EA5E9",
        narration="Switch seamlessly across six analytically synchronized physics arenas — from outdoor stairs and rocky gravel to logistics warehouses, home kitchens, and park lawns.",
    ),
    ActSpec(
        act_id="06_jepa_manifold",
        kind="motion",
        source="act5_jepa_manifold",
        duration=10.0,
        chapter_label="06 · Kinesis-JEPA v2 World Model",
        overlay_badge="",
        overlay_title="",
        accent_hex="#A78BFA",
        narration="Kinesis JEPA v2 prevents latent collapse with five-point-six times higher effective rank, zero-point-nine-nine-seven-six surprise detection, and zero accuracy drop even under twenty-percent camera blackouts.",
    ),
    ActSpec(
        act_id="07_live_benchmarks",
        kind="live",
        source="clip_04_benchmarks_lab.mp4",
        duration=7.5,
        chapter_label="07 · Live 99-Task MuJoCo Lab",
        overlay_badge="LIVE RECORDED WORKBENCH · /#benchmarks",
        overlay_title="Interactive 99-Task Official MuJoCo 3D Trajectory & Dual-View Replay",
        accent_hex="#10B981",
        narration="Inside the online benchmark workbench, inspect and replay every one of ninety-nine official MuJoCo tasks with live 3D trajectories and dual-view RGB streams.",
    ),
    ActSpec(
        act_id="08_results_finale",
        kind="motion",
        source="act6b_results_finale",
        duration=7.5,
        chapter_label="08 · Verified Benchmarks",
        overlay_badge="",
        overlay_title="",
        accent_hex="#34D399",
        narration="Kinesis solves ninety-nine out of ninety-nine MuJoCo tasks, boosts OOD reasoning two-point-five times with DeepSeek V4 Flash, and achieves zero collisions and zero obstacle penetrations across one hundred chaos rounds.",
    ),
    ActSpec(
        act_id="09_outro",
        kind="motion",
        source="act7_outro",
        duration=6.5,
        chapter_label="09 · Open Source",
        overlay_badge="",
        overlay_title="",
        accent_hex="#38BDF8",
        narration="Deploy all five on-device foundation models locally in one command. Kinesis is open source under Apache two point zero.",
    ),
]


def compute_act_timeline() -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    cur = 0.0
    for i, a in enumerate(ACTS):
        s0 = cur
        s1 = s0 + a.duration
        out.append({
            "act_id": a.act_id,
            "kind": a.kind,
            "chapter": a.chapter_label,
            "start_sec": round(s0, 3),
            "end_sec": round(s1, 3),
            "duration": a.duration,
            "accent_hex": a.accent_hex,
            "chime_offsets": [1.0, min(a.duration - 1.2, 3.6)],
        })
        cur = s1 - (XFADE_SEC if i < len(ACTS) - 1 else 0.0)
    return out


# ==============================================================================
# Stage A: Render GPU HTML5/SVG/Canvas Motion Acts via Chrome Metal
# ==============================================================================

def render_motion_acts(keyframes_only: bool = False) -> None:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    stage_url = (HERE / "motion_stage.html").resolve().as_uri()
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    motion_acts = [a for a in ACTS if a.kind == "motion"]
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            headless=True,
            args=["--headless=new", "--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
        page.goto(stage_url, wait_until="load")
        page.wait_for_timeout(300)

        for act in motion_acts:
            # Always capture crisp peak keyframe PNG for Stage-3 Visual Critic
            t_kf = act.duration * 0.74
            page.evaluate("([sid, t]) => window.renderScene(sid, t)", [act.source, t_kf])
            kf_path = KF_DIR / f"{act.act_id}.png"
            page.screenshot(path=str(kf_path))
            print(f"  [GPU-Motion KF] {act.act_id:22s} @ t={t_kf:.2f}s -> {kf_path.name}", flush=True)
            if keyframes_only:
                continue

            out_mp4 = V2_DIR / f"{act.act_id}.mp4"
            n_frames = int(round(act.duration * FPS))
            cmd = [
                ffmpeg_exe, "-y",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(FPS), "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_mp4),
            ]
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            try:
                for fi in range(n_frames):
                    t_sec = fi / float(FPS)
                    page.evaluate("([sid, t]) => window.renderScene(sid, t)", [act.source, t_sec])
                    jpg = page.screenshot(type="jpeg", quality=93)
                    proc.stdin.write(jpg)
            finally:
                proc.stdin.close()
                err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
                rc = proc.wait()
                if rc != 0:
                    raise RuntimeError(f"FFmpeg motion encode failed ({act.act_id}): {err[-500:]}")
            wall = time.perf_counter() - t0
            print(f"  [GPU-Motion]    {act.act_id:22s} {n_frames:3d}f ({act.duration:.1f}s) in {wall:.1f}s ({n_frames/max(0.1,wall):.1f} fps)", flush=True)

        browser.close()


# ==============================================================================
# Stage B: Broadcast Lower-Third Overlay for Real Recorded Live Workbench Clips
# ==============================================================================

def _make_lower_third_png(act: ActSpec, out_png: Path) -> Path:
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im, "RGBA")
    r, g, b = hex_rgb(act.accent_hex)

    # Compact sleek floating glass pill bar at bottom-left (leaves >92% of 3D studio completely clear!)
    f_badge = get_font("mono_bold", 15)
    f_title = get_font("bold", 24)
    bw = d.textbbox((0, 0), act.overlay_badge, font=f_badge)[2]
    tw = d.textbbox((0, 0), act.overlay_title, font=f_title)[2]
    box_w = min(1320, max(bw, tw) + 74)
    x0, y0, x1, y1 = 44, H - 116, 44 + box_w, H - 30

    d.rounded_rectangle((x0, y0, x1, y1), radius=16, fill=(7, 11, 22, 212), outline=(r, g, b, 195), width=2)
    # Glowing accent bar on left edge + live REC dot
    d.rounded_rectangle((x0 + 12, y0 + 14, x0 + 18, y1 - 14), radius=3, fill=(r, g, b, 245))
    d.ellipse((x0 + 32, y0 + 19, x0 + 44, y0 + 31), fill=(251, 113, 133, 255))
    d.text((x0 + 54, y0 + 15), act.overlay_badge, font=f_badge, fill=(min(255, r + 70), min(255, g + 70), min(255, b + 70), 255))
    d.text((x0 + 32, y0 + 44), act.overlay_title, font=f_title, fill=(248, 250, 252, 250))

    im.save(out_png)
    return out_png


def decorate_live_acts() -> List[Path]:
    V2_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    decorated_live: List[Path] = []

    for act in [a for a in ACTS if a.kind == "live"]:
        src_mp4 = CLIPS_DIR / act.source
        if not src_mp4.is_file():
            raise FileNotFoundError(f"Missing live clip {src_mp4}. Run record_workbench.py first.")
        ov_png = V2_DIR / f"{act.act_id}_overlay.png"
        _make_lower_third_png(act, ov_png)
        out_mp4 = V2_DIR / f"{act.act_id}.mp4"

        subprocess.run(
            [
                ffmpeg_exe, "-y",
                "-i", str(src_mp4),
                "-i", str(ov_png),
                "-filter_complex", f"[0:v]scale={W}:{H}:flags=lanczos,fps={FPS},trim=duration={act.duration},setpts=PTS-STARTPTS[bg];[bg][1:v]overlay=0:0:enable='between(t,0.25,{act.duration - 0.35})'",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # Extract keyframe at 50% for Visual Critic
        kf_path = KF_DIR / f"{act.act_id}.png"
        subprocess.run(
            [ffmpeg_exe, "-y", "-ss", str(round(act.duration * 0.5, 2)), "-i", str(out_mp4), "-frames:v", "1", str(kf_path)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        decorated_live.append(out_mp4)
        print(f"  [Live-Decor]    {act.act_id:22s} ({act.duration:.1f}s) -> {out_mp4.name}", flush=True)
    return decorated_live


# ==============================================================================
# Stage C: Synchronized Voiceover Narration + Sidechain-Ducked Stereo Music Bed
# ==============================================================================

def _synth_voice_line(text: str, tmp_aiff: Path, voice: str = "Daniel", rate: int = 182) -> Optional[np.ndarray]:
    try:
        subprocess.run(
            ["/usr/bin/say", "-v", voice, "-r", str(rate), "-o", str(tmp_aiff), text],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        data, sr_in = sf.read(str(tmp_aiff), dtype="float32")
        if data.size == 0:
            return None
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr_in != SR:
            g = np.gcd(int(sr_in), SR)
            data = resample_poly(data, SR // g, int(sr_in) // g).astype(np.float32)
        # Normalize single narration line cleanly
        rms = float(np.sqrt(np.mean(data ** 2)) + 1e-9)
        data = data * min(3.5, 0.14 / rms)
        return np.clip(data, -0.92, 0.92)
    except Exception:
        return None
    finally:
        tmp_aiff.unlink(missing_ok=True)


def build_master_audio(timeline: List[Dict[str, object]], out_wav: Path, with_voiceover: bool = True) -> Path:
    bg_wav = OUT_DIR / "v2_music_bed.wav"
    render_soundtrack(timeline, bg_wav, seed=20261220)
    music, sr = sf.read(str(bg_wav), dtype="float32")
    n = music.shape[0]
    voice_mix = np.zeros((n, 2), dtype=np.float32)
    duck_env = np.ones(n, dtype=np.float32)

    spoken_count = 0
    if with_voiceover:
        for act, tl in zip(ACTS, timeline):
            if not act.narration:
                continue
            tmp_aiff = OUT_DIR / f"_vo_{act.act_id}.aiff"
            line = _synth_voice_line(act.narration, tmp_aiff, voice="Daniel", rate=184)
            if line is None:
                continue
            spoken_count += 1
            t_start = float(tl["start_sec"]) + 0.45
            max_len = int(round((float(tl["duration"]) - 0.65) * SR))
            if len(line) > max_len:
                # Speed-preserve gentle fade trim if slightly longer than act window
                line = line[:max_len]
                fade = min(4800, len(line) // 6)
                line[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            i0 = int(round(t_start * SR))
            i1 = min(n, i0 + len(line))
            seg = line[: i1 - i0]
            voice_mix[i0:i1, 0] += seg
            voice_mix[i0:i1, 1] += seg
            # Smooth sidechain ducking on music bed (-9 dB -> 0.34x) while speaking
            d0 = max(0, i0 - int(0.18 * SR))
            d1 = min(n, i1 + int(0.28 * SR))
            duck_env[d0:d1] = np.minimum(duck_env[d0:d1], 0.32)

    # Smooth ducking envelope with moving average (120 ms attack/release)
    win = int(0.12 * SR)
    kernel = np.ones(win, dtype=np.float32) / float(win)
    duck_smooth = np.convolve(duck_env, kernel, mode="same")
    duck_smooth = np.clip(duck_smooth, 0.30, 1.0)

    master = music * (0.68 if spoken_count > 0 else 0.92) * duck_smooth[:, None] + voice_mix * 0.92
    peak = float(np.max(np.abs(master))) + 1e-9
    if peak > 0.88:
        master = master * (0.88 / peak)
    master = np.tanh(master * 1.1) / np.tanh(1.1) * 0.88

    sf.write(str(out_wav), master.astype(np.float32), SR, subtype="PCM_16")
    print(f"  [Audio]         Master mix saved -> {out_wav.name} (voiceover lines={spoken_count}/{len(ACTS)})", flush=True)
    return out_wav


# ==============================================================================
# Stage D: Seamless FFmpeg XFade Compositing + Workbench Reel + Poster + GIF
# ==============================================================================

def _xfade_concat(segment_paths: List[Path], durations: List[float], audio_wav: Optional[Path], out_mp4: Path, crf: int = 20) -> None:
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg_exe, "-y"]
    for sp in segment_paths:
        cmd += ["-i", str(sp)]
    if audio_wav is not None:
        cmd += ["-i", str(audio_wav)]

    # Build chained xfade filter graph
    filters: List[str] = []
    n = len(segment_paths)
    cur_label = "[0:v]"
    offset = durations[0] - XFADE_SEC
    for i in range(1, n):
        nxt_label = f"[{i}:v]"
        out_label = f"[v{i}]" if i < n - 1 else "[vout]"
        filters.append(f"{cur_label}{nxt_label}xfade=transition=fade:duration={XFADE_SEC}:offset={offset:.3f}{out_label}")
        cur_label = out_label
        offset += durations[i] - XFADE_SEC

    cmd += ["-filter_complex", ";".join(filters), "-map", "[vout]"]
    if audio_wav is not None:
        cmd += ["-map", f"{n}:a", "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += [
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_pipeline_v2(keyframes_only: bool = False, crf: int = 20) -> None:
    t0 = time.perf_counter()
    timeline = compute_act_timeline()
    tot_sec = float(timeline[-1]["end_sec"])

    # Export v2 storyboard JSON
    sb_path = HERE / "storyboard_v2.json"
    sb_path.write_text(
        json.dumps(
            {
                "framework": "Kinesis Code2Video v2 (Real Metal WebGL2 Workbench + GPU HTML5/Canvas Motion + Voiceover)",
                "resolution": [W, H],
                "fps": FPS,
                "xfade_sec": XFADE_SEC,
                "total_duration_sec": tot_sec,
                "acts": timeline,
            },
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[Planner v2] Exported {sb_path.name} ({len(ACTS)} acts, {tot_sec:.2f}s @ 1080p30)", flush=True)

    print("[Stage A] Rendering GPU HTML5/SVG/Canvas Code2Video motion scenes...", flush=True)
    render_motion_acts(keyframes_only=keyframes_only)
    if keyframes_only:
        return

    print("[Stage B] Decorating real recorded live 3D Studio & Workbench clips...", flush=True)
    live_paths = decorate_live_acts()

    print("[Stage C] Synthesizing synchronized English voiceover + sidechain-ducked stereo score...", flush=True)
    master_wav = build_master_audio(timeline, OUT_DIR / "v2_master_audio.wav", with_voiceover=True)

    print("[Stage D] Assembling flagship Code2Video v2 MP4 + Standalone Live Workbench Reel...", flush=True)
    all_segments = [V2_DIR / f"{a.act_id}.mp4" for a in ACTS]
    all_durs = [a.duration for a in ACTS]
    flagship_mp4 = ASSETS_DIR / "kinesis_demo.mp4"
    _xfade_concat(all_segments, all_durs, master_wav, flagship_mp4, crf=crf)

    # Also compile standalone pure-recorded Live Workbench Demo Reel (all 4 live clips!)
    live_acts = [a for a in ACTS if a.kind == "live"]
    live_tl = []
    cur = 0.0
    for i, a in enumerate(live_acts):
        live_tl.append({"start_sec": cur, "end_sec": cur + a.duration, "duration": a.duration, "chime_offsets": [1.0]})
        cur += a.duration - (XFADE_SEC if i < len(live_acts) - 1 else 0.0)
    wb_wav = render_soundtrack(live_tl, OUT_DIR / "v2_workbench_audio.wav", seed=2026)
    wb_mp4 = ASSETS_DIR / "kinesis_workbench_demo.mp4"
    _xfade_concat(live_paths, [a.duration for a in live_acts], wb_wav, wb_mp4, crf=crf)

    # Export Poster PNG from Act 1 peak (with live inset or crisp Act 1 hero)
    poster_path = ASSETS_DIR / "kinesis_demo_poster.png"
    (KF_DIR / "01_opening.png").replace(KF_DIR / "01_opening.png")
    Image.open(KF_DIR / "01_opening.png").save(poster_path, optimize=True)

    # Export high-motion README Teaser GIF sampling BOTH live moving robots AND GPU Code2Video scenes!
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    gif_path = ASSETS_DIR / "kinesis_demo_preview.gif"
    pal_path = OUT_DIR / "v2_gif_pal.png"
    select_expr = (
        "between(t,2.2,3.8)+"
        "between(t,11.0,13.4)+"
        "between(t,24.0,26.0)+"
        "between(t,33.5,35.8)+"
        "between(t,43.0,45.2)+"
        "between(t,52.5,54.5)+"
        "between(t,60.5,62.5)"
    )
    vf = f"select='{select_expr}',setpts=N/FRAME_RATE/TB,fps=8,scale=760:-1:flags=lanczos"
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(flagship_mp4), "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff", str(pal_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(flagship_mp4), "-i", str(pal_path), "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3", str(gif_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    wall = time.perf_counter() - t0
    print(
        f"\n[Code2Video v2 DONE in {wall:.1f}s]\n"
        f"  Flagship Demo  : {flagship_mp4} ({flagship_mp4.stat().st_size / 1048576:.2f} MB)\n"
        f"  Live Workbench : {wb_mp4} ({wb_mp4.stat().st_size / 1048576:.2f} MB)\n"
        f"  Poster         : {poster_path} ({poster_path.stat().st_size / 1024:.1f} KB)\n"
        f"  README GIF     : {gif_path} ({gif_path.stat().st_size / 1048576:.2f} MB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Kinesis Code2Video v2 Hybrid Pipeline")
    parser.add_argument("--keyframes-only", action="store_true")
    parser.add_argument("--crf", type=int, default=20)
    args = parser.parse_args()
    run_pipeline_v2(keyframes_only=args.keyframes_only, crf=args.crf)


if __name__ == "__main__":
    main()
