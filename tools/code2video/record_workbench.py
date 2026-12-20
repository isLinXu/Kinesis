#!/usr/bin/env python3
"""Live 3D Studio & Online Benchmark Workbench Demo Recorder (Chrome Metal WebGL2 + CDP).

Starts a dedicated high-FPS in-process Kinesis runtime (`preload_models=False`, steady 25 Hz),
drives real interactive multi-embodiment, full-duplex voice barge-in, JEPA obstacle avoidance,
6-terrain locomotion, and 99-task MuJoCo benchmark replay in Chrome (Apple Metal GPU),
and exports constant-30fps 1920x1080 H.264 MP4 clips for Code2Video v2 compositing.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

import imageio_ffmpeg
from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua.config import load_config
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


CLIPS_DIR = Path(__file__).resolve().parent / "out" / "clips"
TARGET_FPS = 30
OUT_W, OUT_H = 1920, 1080
VIEW_W, VIEW_H = 1600, 900


def _post_api(port: int, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


class CDPRecorder:
    """Captures exact-timestamp Chrome CDP screencast frames and resamples to CFR 30fps 1080p MP4."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.cdp = page.context.new_cdp_session(page)
        self._frames: List[Tuple[float, bytes]] = []
        self._recording = False
        self._t0 = 0.0
        self.cdp.on("Page.screencastFrame", self._on_frame)

    def _on_frame(self, ev: Dict[str, Any]) -> None:
        if self._recording:
            ts = float(ev.get("metadata", {}).get("timestamp") or time.perf_counter())
            raw = base64.b64decode(ev["data"])
            self._frames.append((ts, raw))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception:
            pass

    def start(self) -> None:
        self._frames.clear()
        self._recording = True
        self._t0 = time.perf_counter()
        self.cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 92,
                "maxWidth": VIEW_W,
                "maxHeight": VIEW_H,
                "everyNthFrame": 1,
            },
        )

    def stop_and_encode(
        self,
        out_mp4: Path,
        target_duration: float | None = None,
        speed_mult: float = 1.0,
    ) -> Dict[str, Any]:
        self._recording = False
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        wall_dur = max(0.5, time.perf_counter() - self._t0)

        # Fallback: if Chrome stayed visually static and emitted few frames, add current screenshot
        if len(self._frames) < 2:
            png_bytes = self.page.screenshot(type="jpeg", quality=92)
            self._frames.append((time.perf_counter(), png_bytes))

        # Normalize timestamps to [0, raw_dur]
        t_first = self._frames[0][0]
        rel_frames: List[Tuple[float, bytes]] = [(max(0.0, ts - t_first), data) for ts, data in self._frames]
        raw_dur = max(wall_dur, rel_frames[-1][0] + 0.05)

        out_dur = target_duration if target_duration is not None else (raw_dur / max(0.25, speed_mult))
        n_out = max(15, int(round(out_dur * TARGET_FPS)))

        # Decode unique captured frames lazily via cache so resampling is super fast
        decoded_cache: Dict[int, bytes] = {}

        def _get_rgb(idx: int) -> bytes:
            if idx not in decoded_cache:
                im = Image.open(io.BytesIO(rel_frames[idx][1])).convert("RGB")
                if im.size != (OUT_W, OUT_H):
                    im = im.resize((OUT_W, OUT_H), Image.Resampling.LANCZOS)
                decoded_cache[idx] = im.tobytes()
            return decoded_cache[idx]

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{OUT_W}x{OUT_H}",
            "-r", str(TARGET_FPS),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        cursor = 0
        try:
            for f_i in range(n_out):
                t_src = (f_i / float(max(1, n_out - 1))) * raw_dur
                while cursor + 1 < len(rel_frames) and rel_frames[cursor + 1][0] <= t_src:
                    cursor += 1
                proc.stdin.write(_get_rgb(cursor))
        finally:
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"FFmpeg encode failed for {out_mp4.name}: {err[-600:]}")

        # Save mid-clip keyframe PNG for visual QA inspection!
        mid_idx = len(rel_frames) // 2
        Image.open(io.BytesIO(rel_frames[mid_idx][1])).convert("RGB").save(
            out_mp4.with_suffix(".png"), optimize=True
        )
        info = {
            "clip": out_mp4.name,
            "captured_frames": len(rel_frames),
            "capture_fps": round(len(rel_frames) / max(0.1, wall_dur), 1),
            "wall_sec": round(wall_dur, 2),
            "output_sec": round(out_dur, 2),
            "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        }
        print(
            f"  [Recorded] {info['clip']:28s} | raw={info['captured_frames']:3d}f ({info['capture_fps']:4.1f}fps, {info['wall_sec']:.1f}s) "
            f"-> CFR 30fps {info['output_sec']:.1f}s ({info['size_mb']:.2f} MB)",
            flush=True,
        )
        return info


def start_recording_server(port: int = 8798) -> Tuple[RUARuntime, asyncio.AbstractEventLoop]:
    cfg = load_config()
    cfg.server.host = "127.0.0.1"
    cfg.server.port = port
    cfg.server.control_hz = 25
    rt = RUARuntime(cfg)
    # Disable heavy background model preload during UI capture so the 25Hz control loop runs locked at 25.0 Hz
    loop = asyncio.new_event_loop()

    async def _boot() -> None:
        srv = RUAWebServer(rt)
        await rt.start(preload_models=False)
        await srv.start()

    def _run() -> None:
        asyncio.set_event_loop(loop)
        loop.run_until_complete(_boot())
        loop.run_forever()

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    time.sleep(0.8)
    return rt, loop


def record_all_clips(port: int = 8798) -> List[Dict[str, Any]]:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    rt, loop = start_recording_server(port)
    manifest: List[Dict[str, Any]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            headless=True,
            args=[
                "--headless=new",
                "--use-gl=angle",
                "--use-angle=metal",
                "--enable-webgl",
                "--ignore-gpu-blocklist",
                "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding",
            ],
        )
        page = browser.new_page(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
        page.goto(f"http://127.0.0.1:{port}", wait_until="domcontentloaded")
        # Wait for all 3D CAD meshes (Franka 134k + Microduck 107k + Go2 196k) and HDRI to finish loading
        page.wait_for_timeout(3200)
        rec = CDPRecorder(page)

        # ------------------------------------------------------------------
        # CLIP 1: Live Barge-In Voice Redirect + JEPA Dynamic Obstacle Avoidance (~13.0s)
        # ------------------------------------------------------------------
        print("[Record 1/4] Live 3D Studio: Voice Barge-In + JEPA Dynamic Obstacle Avoidance...", flush=True)
        _post_api(port, "/v1/reset", {})
        page.click('[data-env="optical_lab"]')
        page.click('[data-focus="overview"]')
        page.wait_for_timeout(600)

        rec.start()
        # Trigger real JEPA Disturbance + Dynamic Obstacle demo (move red_mug + spawn oscillating obstacle!)
        page.click('[data-demo="jepa_disturbance"]')
        page.wait_for_timeout(7200)
        # Mid-motion voice barge-in redirect to another object + zone!
        _post_api(port, "/v1/command", {"text": "等等！先改把蓝色方块放到C区回收盒，同时让小黄鸭打招呼"})
        page.wait_for_timeout(7300)
        manifest.append(rec.stop_and_encode(CLIPS_DIR / "clip_01_bargein_jepa.mp4", target_duration=13.0))

        # ------------------------------------------------------------------
        # CLIP 2: 4-Channel Multi-Embodiment Choreography (DexHand + Microduck 4 Colorways + Unitree Go2)
        # ------------------------------------------------------------------
        print("[Record 2/4] Live 4-Channel Multi-Embodiment: DexHand + Microduck 4 Colorways + Go2...", flush=True)
        _post_api(port, "/v1/reset", {})
        page.click('[data-env="optical_lab"]')
        page.click('[data-focus="arm"]')
        _post_api(port, "/v1/dexhand/command", {"mount": True, "gesture": "peace"})
        page.wait_for_timeout(500)

        rec.start()
        # Show mounted 5-finger DexHand gestures live
        page.wait_for_timeout(1200)
        _post_api(port, "/v1/dexhand/command", {"gesture": "pinch"})
        page.wait_for_timeout(1100)
        _post_api(port, "/v1/dexhand/command", {"gesture": "wave"})
        page.wait_for_timeout(1100)

        # Focus on Pollen / NVIDIA Microduck & cycle all 4 official colorways + greet!
        page.click('[data-focus="microduck"]')
        _post_api(port, "/v1/desktop_robot/command", {"action": "greet"})
        page.wait_for_timeout(1200)
        for cw in ("charcoal", "purple", "blue", "classic"):
            _post_api(port, "/v1/desktop_robot/command", {"colorway": cw, "action": "happy" if cw == "purple" else "greet"})
            page.wait_for_timeout(1050)

        # Focus on Unitree Go2 12-DOF CAD & paw wave + trot!
        page.click('[data-focus="go2"]')
        _post_api(port, "/v1/quadruped/command", {"action": "wave_hand"})
        page.wait_for_timeout(1600)
        _post_api(port, "/v1/quadruped/command", {"action": "trot", "duration": 2.5})
        page.wait_for_timeout(1800)
        manifest.append(rec.stop_and_encode(CLIPS_DIR / "clip_02_embodiments.mp4", target_duration=10.5))

        # ------------------------------------------------------------------
        # CLIP 3: 6 Analytically Synchronized Real-World Physics Terrains Flythrough
        # ------------------------------------------------------------------
        print("[Record 3/4] Live 6 Real-World Physics Terrains + Go2 Stair Climbing...", flush=True)
        page.click('[data-focus="go2"]')
        page.click('[data-env="outdoor_stairs_ramp"]')
        _post_api(port, "/v1/quadruped/command", {"action": "climb_stairs"})
        page.wait_for_timeout(500)

        rec.start()
        # 1. Outdoor 4-step stairs & 15 deg ramp (Go2 actually climbs stairs!)
        page.wait_for_timeout(2800)
        # 2. Rough rocky gravel
        page.click('[data-env="rough_rocks_gravel"]')
        _post_api(port, "/v1/quadruped/command", {"action": "patrol"})
        page.wait_for_timeout(1700)
        # 3. Industrial logistics warehouse
        page.click('[data-env="warehouse_logistics"]')
        _post_api(port, "/v1/quadruped/command", {"action": "trot", "duration": 3.0})
        page.wait_for_timeout(1600)
        # 4. Home oak kitchen (overview)
        page.click('[data-focus="overview"]')
        page.click('[data-env="home_kitchen"]')
        page.wait_for_timeout(1600)
        # 5. Urban park grass lawn
        page.click('[data-env="park_grass_lawn"]')
        _post_api(port, "/v1/quadruped/command", {"action": "wave_hand"})
        page.wait_for_timeout(1700)
        manifest.append(rec.stop_and_encode(CLIPS_DIR / "clip_03_terrains.mp4", target_duration=8.5))

        # ------------------------------------------------------------------
        # CLIP 4: Live Online 99-Task MuJoCo Verification Workbench (/#benchmarks)
        # ------------------------------------------------------------------
        print("[Record 4/4] Live Online Benchmark Lab (/#benchmarks): 3D Trajectory Replay...", flush=True)
        page.click("#btn-mode-bench")
        page.wait_for_timeout(1600)
        # Select a cached LIBERO trajectory row if visible so dual-view MuJoCo frames + 3D trajectory load
        page.evaluate("""() => {
            const rows = Array.from(document.querySelectorAll('.bench-task-row, .task-item, [data-task-key]'));
            const lib = rows.find(r => (r.innerText || '').toLowerCase().includes('spatial') || (r.dataset.taskKey || '').includes('libero'));
            if (lib) lib.click();
            else if (rows[0]) rows[0].click();
        }""")
        page.wait_for_timeout(1200)

        rec.start()
        # Start live step-by-step playback of the 3D trajectory + MuJoCo Exo/Wrist frames!
        page.evaluate("""() => {
            const btn = document.getElementById('btn-pb-toggle');
            if (btn && btn.innerText.includes('播放')) btn.click();
        }""")
        page.wait_for_timeout(3200)
        # Switch 3D trajectory camera preset mid-replay (Top XY -> 3D Perspective)
        page.evaluate("document.querySelector('.traj-view-btn[data-view=\"top\"]')?.click()")
        page.wait_for_timeout(1800)
        page.evaluate("document.querySelector('.traj-view-btn[data-view=\"3d\"]')?.click()")
        page.wait_for_timeout(2500)
        manifest.append(rec.stop_and_encode(CLIPS_DIR / "clip_04_benchmarks_lab.mp4", target_duration=7.5))

        browser.close()

    (CLIPS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[Record] All 4 live workbench clips saved ->", CLIPS_DIR, flush=True)
    return manifest


if __name__ == "__main__":
    record_all_clips()
