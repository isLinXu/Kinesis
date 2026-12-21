#!/usr/bin/env python3
"""Capture the Kinesis simulation and benchmark UI in Chrome.
Arm demos use lossless control-sequence recording followed by frame-stepped WebGL
playback. Other clips use timestamped live CDP screencasts.
"""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import imageio_ffmpeg
import numpy as np
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua.config import load_config
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


CLIPS_DIR = Path(__file__).resolve().parent / "out" / "clips"
TARGET_W, TARGET_H, TARGET_FPS = 1920, 1080, 30
CAPTURE_W, CAPTURE_H = 1600, 900


ARM_FRAMES = int(11.5 * TARGET_FPS)


class CaptureRuntime(RUARuntime):
    """Keep every simulated tick before the live WebSocket coalesces updates."""

    frames = None

    async def start_demo(self, scenario_id):
        result = await super().start_demo(scenario_id)
        self.frames = []
        return result

    def _publish(self, frame):
        if self.frames is None:
            return super()._publish(frame)
        if len(self.frames) < ARM_FRAMES:
            # Freeze nested lists now, before the next controller step mutates them.
            self.frames.append(json.dumps(frame, ensure_ascii=False))


def capture_arm(page, rt, scenario, dest):
    page.click(f'.btn-demo[data-demo="{scenario}"]')
    deadline = time.monotonic() + 180
    while rt.frames is None or len(rt.frames) < ARM_FRAMES:
        if time.monotonic() > deadline:
            raise TimeoutError(f"{scenario}: simulation did not finish")
        page.wait_for_timeout(100)
    frames = rt.frames
    seq = [json.loads(f)["control_seq"] for f in frames]
    if seq != list(range(seq[0], seq[0] + ARM_FRAMES)):
        raise RuntimeError("Dropped simulation tick")
    print(scenario, "control sequence", seq[0], seq[-1], flush=True)
    cdp = page.context.new_cdp_session(page)
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "image2pipe", "-framerate", str(TARGET_FPS), "-c:v", "mjpeg",
           "-i", "-", "-vf", f"scale={TARGET_W}:{TARGET_H}:flags=lanczos",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    start = time.perf_counter()
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, frame in enumerate(frames):
            # Use the application's own message handler, HUD and all three cameras.
            rendered = page.evaluate("""data => new Promise(resolve => {
                window.captureSocket.dispatchEvent(new MessageEvent('message', {data}));
                requestAnimationFrame(() => {
                    const r = window.__kinesisRenderer;
                    r.render();
                    resolve(r.renderedControlSeq);
                });
            })""", frame)
            if rendered != seq[i]:
                raise RuntimeError(f"Expected {seq[i]}, rendered {rendered}")
            jpeg = cdp.send("Page.captureScreenshot", {
                "format": "jpeg", "quality": 95, "optimizeForSpeed": True})
            raw = base64.b64decode(jpeg["data"])
            proc.stdin.write(raw)
            if i == ARM_FRAMES // 2:
                cv2.imwrite(str(dest.with_suffix(".png")), cv2.imdecode(
                    np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR))
            if i % 90 == 0:
                print(scenario, i, round(time.perf_counter()-start, 1), flush=True)
    if proc.returncode:
        raise RuntimeError(f"Failed to encode {dest}")
    rt.frames = None
    cdp.detach()
    return dict(clip=dest.name, captured_frames=len(seq), duration_sec=11.5,
                mode="simulation_steps", simulation_fps=TARGET_FPS,
                render_seconds=round(time.perf_counter()-start, 2),
                first_seq=seq[0], last_seq=seq[-1])


class CDPRecorder:
    """Captures exact-timestamp Chrome Metal compositor frames and writes constant-30fps 1080p MP4."""

    def __init__(self, page: Page) -> None:
        self.page = page
        self.cdp = page.context.new_cdp_session(page)
        self._frames: List[Tuple[float, bytes]] = []
        self._active = False
        self._t0 = 0.0
        self.cdp.on("Page.screencastFrame", self._on_frame)

    def _on_frame(self, ev: dict) -> None:
        if self._active:
            ts = time.perf_counter() - self._t0
            raw = base64.b64decode(ev["data"])
            self._frames.append((ts, raw))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})
        except Exception:
            pass

    def start(self) -> None:
        self._frames = []
        self._t0 = time.perf_counter()
        self._active = True
        self.cdp.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 93,
                "maxWidth": CAPTURE_W,
                "maxHeight": CAPTURE_H,
                "everyNthFrame": 1,
            },
        )

    def stop_and_encode(self, out_mp4: Path, duration_sec: float, crf: int = 18) -> dict:
        self._active = False
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        actual_wall = time.perf_counter() - self._t0
        frames = list(self._frames)
        self._frames = []
        if not frames:
            raise RuntimeError(f"No CDP frames captured for {out_mp4.name}")

        # Resample onto exact constant 30fps grid over `duration_sec`
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24", "-s", f"{TARGET_W}x{TARGET_H}",
            "-r", str(TARGET_FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        n_out = int(round(duration_sec * TARGET_FPS))
        src_idx = 0
        cached_idx = -1
        cached_bgr = None

        # Pre-decode only when src_idx advances (super fast!)
        try:
            for i in range(n_out):
                t_target = i * actual_wall / n_out
                while src_idx + 1 < len(frames) and frames[src_idx + 1][0] <= t_target:
                    src_idx += 1
                if src_idx != cached_idx:
                    arr = np.frombuffer(frames[src_idx][1], dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img.shape[1] != TARGET_W or img.shape[0] != TARGET_H:
                        img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_CUBIC)
                    cached_bgr = img
                    cached_idx = src_idx
                assert cached_bgr is not None
                proc.stdin.write(cached_bgr.tobytes())
        finally:
            proc.stdin.close()
            err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
            if proc.wait() != 0:
                raise RuntimeError(f"FFmpeg encode failed for {out_mp4.name}:\n{err[-800:]}")

        # Save mid-clip preview PNG for Visual Critic check
        mid_img = cv2.imdecode(np.frombuffer(frames[len(frames) // 2][1], dtype=np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out_mp4.with_suffix(".png")), mid_img)

        eff_fps = len(frames) / max(0.1, actual_wall)
        info = {
            "clip": out_mp4.name,
            "captured_frames": len(frames),
            "capture_fps": round(eff_fps, 1),
            "duration_sec": duration_sec,
            "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        }
        print(f"  [Recorded] {info['clip']:38s} | {info['captured_frames']:3d} raw frames ({info['capture_fps']:4.1f} fps) -> {duration_sec:.1f}s ({info['size_mb']:.2f} MB)", flush=True)
        return info


def _post_api(page: Page, path: str, body: dict) -> None:
    page.evaluate(
        "async ([p, b]) => { await fetch(p, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(b)}); }",
        [path, body],
    )


def record_all_workbench_clips(port: int = 8799) -> List[dict]:
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    cfg.server.host = "127.0.0.1"
    cfg.server.port = port
    cfg.server.control_hz = TARGET_FPS
    rt = CaptureRuntime(cfg)
    srv = RUAWebServer(rt)

    stop_evt = threading.Event()

    def _run_server() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _go() -> None:
            await srv.start(preload_models=False)
            while not stop_evt.is_set():
                await asyncio.sleep(0.1)
            await srv.stop()

        loop.run_until_complete(_go())

    th = threading.Thread(target=_run_server, daemon=True)
    th.start()
    time.sleep(1.0)

    manifest: List[dict] = []
    base_url = f"http://127.0.0.1:{port}"

    try:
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
            page = browser.new_page(viewport={"width": CAPTURE_W, "height": CAPTURE_H}, device_scale_factor=1)
            page.add_init_script("""window.WebSocket = class extends WebSocket {
                constructor(...args) {
                    super(...args);
                    if (this.url.endsWith('/ws')) window.captureSocket = this;
                }
            }""")
            page.goto(base_url, wait_until="domcontentloaded")
            # Wait for Three.js HDRI PBR CAD meshes (Franka 134k + Microduck 107k + Go2 196k) to finish loading!
            page.wait_for_timeout(4200)
            # CDP does not capture the system cursor. Mark actual pointer presses.
            page.evaluate("""() => document.addEventListener('pointerdown', e => {
                const ring = document.createElement('div');
                ring.style.cssText = `position:fixed;pointer-events:none;z-index:99999;
                  left:${e.clientX-18}px;top:${e.clientY-18}px;width:36px;height:36px;
                  border:3px solid #53ffda;border-radius:50%`;
                document.body.append(ring);
                ring.animate([{transform:'scale(.4)'},{transform:'scale(2)',opacity:0}],
                             700).onfinish = () => ring.remove();
            }, true)""")
            rec = CDPRecorder(page)

            # ------------------------------------------------------------------
            for scenario, file in [("barge_in_redirect", "clip_w1_barge_in.mp4"),
                                   ("jepa_disturbance", "clip_w2_jepa_obstacle.mp4")]:
                _post_api(page, "/v1/reset", {})
                page.wait_for_timeout(500)
                manifest.append(capture_arm(page, rt, scenario, CLIPS_DIR / file))

            # Clip W3: Live 4-Channel Multi-Embodiment Choreography + 6 Physics Terrains
            # ------------------------------------------------------------------
            _post_api(page, "/v1/reset", {})
            page.wait_for_timeout(500)
            rec.start()
            # 0.0-3.8s: Mount 5-Finger DexHand + focus arm + semantic gestures!
            page.click('.s2r-pill[data-focus="arm"]')
            _post_api(page, "/v1/dexhand/command", {"action": "mount_arm", "mounted": True})
            page.wait_for_timeout(900)
            _post_api(page, "/v1/dexhand/command", {"action": "gesture", "gesture": "peace"})
            page.wait_for_timeout(1100)
            _post_api(page, "/v1/dexhand/command", {"action": "gesture", "gesture": "wave"})
            page.wait_for_timeout(1300)

            # 3.3-7.8s: Focus Microduck + greet + cycle all 4 official colorways LIVE!
            page.click('.s2r-pill[data-focus="microduck"]')
            page.wait_for_timeout(700)
            _post_api(page, "/v1/desktop_robot/command", {"action": "greet"})
            for cw in ("charcoal", "purple", "blue", "classic"):
                page.evaluate(f"document.querySelector('.duck-color-btn[data-colorway=\"{cw}\"]')?.click()")
                page.wait_for_timeout(850)

            # 7.8-15.5s: Focus Unitree Go2 + 6 Real-World Terrains + Climb Stairs & Wave!
            page.click('.s2r-pill[data-focus="go2"]')
            page.wait_for_timeout(550)
            page.click('.s2r-pill[data-env="outdoor_stairs_ramp"]')
            page.wait_for_timeout(450)
            _post_api(page, "/v1/quadruped/command", {"action": "climb_stairs"})
            page.wait_for_timeout(2400)
            page.click('.s2r-pill[data-env="rough_rocks_gravel"]')
            _post_api(page, "/v1/quadruped/command", {"action": "trot", "duration": 2.2})
            page.wait_for_timeout(1500)
            page.click('.s2r-pill[data-env="warehouse_logistics"]')
            page.wait_for_timeout(1200)
            page.click('.s2r-pill[data-env="home_kitchen"]')
            page.wait_for_timeout(1100)
            page.click('.s2r-pill[data-env="park_grass_lawn"]')
            _post_api(page, "/v1/quadruped/command", {"action": "wave_hand"})
            page.wait_for_timeout(1600)
            manifest.append(rec.stop_and_encode(CLIPS_DIR / "clip_w3_multi_embodiment_terrains.mp4", duration_sec=15.0))

            # ------------------------------------------------------------------
            # Clip W4: Live Online 99-Task MuJoCo Verification Workbench (/#benchmarks)
            # ------------------------------------------------------------------
            rec.start()
            page.click("#btn-mode-bench")
            page.wait_for_timeout(1400)
            page.click('.bench-status-pill[data-status="cached"]')
            cards = page.locator("#bench-task-list .bench-item:has(.b-traj) .bench-item-title")
            for idx in (0, 2):
                cards.nth(idx).click()
                # Loading a cached trajectory starts playback automatically.
                page.wait_for_function("Number(document.querySelector('#bench-scrubber').max) > 1")
                page.wait_for_timeout(6100)
            manifest.append(rec.stop_and_encode(CLIPS_DIR / "clip_w4_benchmark_workbench.mp4", duration_sec=14))

            browser.close()
    finally:
        stop_evt.set()
        th.join(timeout=3.0)

    (CLIPS_DIR / "workbench_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[Workbench Recorder] Finished {len(manifest)} live clips -> {CLIPS_DIR}", flush=True)
    return manifest


if __name__ == "__main__":
    record_all_workbench_clips()
