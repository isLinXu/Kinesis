"""Real Dual-Camera Ingestion Manager (OpenCV USB/RTSP, RealSense D435i, Browser WebRTC).

Unifies simulated WebGL2 dual-camera frames and physical real-world cameras under one
interface so RealModelHub (DINOv2-small Vision-JEPA & Grounding-DINO-tiny) runs identically
on both Sim2Real renders and real physical camera video streams.
"""

from __future__ import annotations

import base64
import threading
import time
from typing import Any, Dict, List, Optional

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import pyrealsense2 as rs  # type: ignore
    HAS_REALSENSE = True
except ImportError:
    HAS_REALSENSE = False


class _OpenCVWorker:
    """Background grabber thread for a physical USB/Continuity/RTSP camera via OpenCV."""

    def __init__(self, source: Any) -> None:
        self.source = source
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._captured_at = 0.0
        self._fps: float = 0.0
        self._error: str = ""
        self._connected: bool = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if not HAS_CV2:
            self._error = "OpenCV (cv2) not installed in current Python"
            return
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self._error = f"Unable to open camera source: {self.source}"
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._connected = True
        frames = 0
        t_start = time.perf_counter()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                captured_at = time.monotonic()
                if not ok or frame is None:
                    time.sleep(0.03)
                    continue
                ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()
                        self._captured_at = captured_at
                frames += 1
                dt = time.perf_counter() - t_start
                if dt >= 1.0:
                    self._fps = round(frames / dt, 1)
                    frames = 0
                    t_start = time.perf_counter()
                time.sleep(0.015)
        finally:
            cap.release()
            self._connected = False

    def timed_frame(self):
        with self._lock:
            return self._latest_jpeg, self._captured_at

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def status(self) -> Dict[str, Any]:
        return {
            "connected": self._connected,
            "fps": self._fps,
            "error": self._error,
            "source": str(self.source),
        }

    def stop(self) -> None:
        self._stop.set()


class _RealSenseWorker:
    """Real Intel RealSense D435i/D455 aligned RGB + Depth stream capture."""

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._captured_at = 0.0
        self.serial = None
        self._rgbd = None
        self._latest_depth_m: float = 0.0
        self._connected: bool = False
        self._error: str = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        if not HAS_REALSENSE or not HAS_CV2:
            self._error = "Requires pyrealsense2 + opencv-python (pip install pyrealsense2)"
            return
        try:
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            profile = pipeline.start(config)
            self.serial = profile.get_device().get_info(rs.camera_info.serial_number)
            depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            align = rs.align(rs.stream.color)
            self._connected = True
            while not self._stop.is_set():
                frames = pipeline.wait_for_frames(timeout_ms=1000)
                captured_at = time.monotonic()
                aligned = align.process(frames)
                c_frame = aligned.get_color_frame()
                d_frame = aligned.get_depth_frame()
                if not c_frame:
                    continue
                import numpy as np
                bgr = np.asanyarray(c_frame.get_data())
                ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                rgbd = None
                center_d = 0.0
                if d_frame:
                    depth_raw = np.asanyarray(d_frame.get_data())
                    center_d = float(depth_raw[240, 320]) * float(depth_scale)
                    intr = c_frame.profile.as_video_stream_profile().intrinsics
                    # OpenCV accepts forward Brown coefficients, not inverse Brown.
                    if intr.model == rs.distortion.brown_conrady or not any(intr.coeffs):
                        k = [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]]
                        rgbd = (bgr.copy(), depth_raw.astype(np.float32)*depth_scale,
                                k, captured_at, np.asarray(intr.coeffs, float))
                if ok:
                    with self._lock:
                        self._latest_jpeg = buf.tobytes()
                        self._captured_at = captured_at
                        self._latest_depth_m = round(center_d, 3)
                        self._rgbd = rgbd
            pipeline.stop()
        except Exception as exc:
            self._error = str(exc)[:160]
        finally:
            self._connected = False

    def timed_frame(self):
        with self._lock:
            return self._latest_jpeg, self._captured_at

    def latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def status(self) -> Dict[str, Any]:
        return {
            "connected": self._connected,
            "center_depth_m": self._latest_depth_m,
            "error": self._error,
            "source": "realsense_d435i", "serial": self.serial,
        }

    def stop(self) -> None:
        self._stop.set()


class RealCameraManager:
    """Manages Sim2Real Dual-Camera slots (exo & wrist) across Sim, WebCam, OpenCV, and RealSense."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.slots: Dict[str, Dict[str, Any]] = {
            "exo": {"mode": "sim_webgl", "source": "sim_zed2i", "status": "sim_active", "error": "", "fps": 25.0},
            "wrist": {"mode": "sim_webgl", "source": "sim_d435i", "status": "sim_active", "error": "", "fps": 25.0},
        }
        self._workers: Dict[str, Any] = {}
        self._latest_jpegs: Dict[str, bytes] = {}
        self._last_frame_ts: Dict[str, float] = {}

    def scan_available(self) -> Dict[str, Any]:
        cv_indices: List[int] = []
        if HAS_CV2:
            for idx in range(3):
                try:
                    cap = cv2.VideoCapture(idx)
                    if cap.isOpened():
                        cv_indices.append(idx)
                    cap.release()
                except Exception:
                    pass
        return {
            "opencv_available": HAS_CV2,
            "opencv_camera_indices": cv_indices,
            "realsense_sdk_available": HAS_REALSENSE,
            "browser_webrtc_supported": True,
        }

    def configure_slot(self, cam_id: str, mode: str, source: Any = 0) -> Dict[str, Any]:
        if cam_id not in self.slots:
            return {"ok": False, "error": f"Unknown camera slot: {cam_id}"}

        # Tear down any previous hardware worker
        old = self._workers.pop(cam_id, None)
        if old is not None:
            old.stop()

        if mode == "sim_webgl":
            self.slots[cam_id] = {"mode": "sim_webgl", "source": f"sim_{cam_id}", "status": "sim_active", "error": "", "fps": 25.0}
            return {"ok": True, "slot": self.slots[cam_id]}

        if mode == "browser_webcam":
            self.slots[cam_id] = {"mode": "browser_webcam", "source": str(source or "webrtc_cam"), "status": "streaming", "error": "", "fps": 15.0}
            return {"ok": True, "slot": self.slots[cam_id]}

        if mode == "opencv":
            src: Any = int(source) if str(source).isdigit() else str(source)
            worker = _OpenCVWorker(src)
            self._workers[cam_id] = worker
            self.slots[cam_id] = {"mode": "opencv", "source": str(src), "status": "connecting", "error": "", "fps": 0.0}
            return {"ok": True, "slot": self.slots[cam_id]}

        if mode == "realsense":
            worker = _RealSenseWorker()
            self._workers[cam_id] = worker
            self.slots[cam_id] = {"mode": "realsense", "source": "d435i", "status": "connecting", "error": "", "fps": 0.0}
            return {"ok": True, "slot": self.slots[cam_id]}

        return {"ok": False, "error": f"Unsupported camera mode: {mode}"}

    def ingest_jpeg_b64(self, cam_id: str, b64_data: str) -> Optional[bytes]:
        if cam_id not in self.slots:
            return None
        try:
            raw_b64 = b64_data.split(",", 1)[1] if "," in b64_data else b64_data
            raw = base64.b64decode(raw_b64)
            with self._lock:
                self._latest_jpegs[cam_id] = raw
                self._last_frame_ts[cam_id] = time.time()
            return raw
        except Exception:
            return None

    def inspect_rgbd(self, cam_id, *, instances=False):
        from .rgbd import locate
        if instances:
            from .instances import detect as locate
        slot = self.slots[cam_id]
        worker = self._workers.get(cam_id)
        if slot["mode"] != "realsense" or not isinstance(worker, _RealSenseWorker):
            return {"status": "no_rgbd"}
        with worker._lock:
            frame = worker._rgbd
        if not frame or not worker._connected:
            return {"status": "unavailable"}
        bgr, depth, k, at, coeffs = frame
        result = locate(bgr, depth, k, time.monotonic()-at, coeffs)
        if slot is not self.slots[cam_id] or worker is not self._workers.get(cam_id) or not worker._connected:
            return {"status": "source_changed"}
        if time.monotonic()-at > .12:
            return {"status": "stale"}
        if instances:
            result["_rgb"] = bgr[:,:,::-1]
        return dict(result, device="realsense:"+worker.serial, captured_at=at)

    def device_id(self, cam_id):
        slot = self.slots[cam_id]
        if slot["mode"] == "realsense":
            serial = getattr(self._workers.get(cam_id), "serial", None)
            return "realsense:"+serial if serial else None
        if slot["mode"] == "opencv" and str(slot["source"]).isdigit():
            return "opencv:"+str(slot["source"])
        return None

    def timed_frame(self, cam_id: str):
        worker = self._workers.get(cam_id)
        return worker.timed_frame() if worker else (None, 0.0)

    def get_latest_jpeg(self, cam_id: str) -> Optional[bytes]:
        worker = self._workers.get(cam_id)
        if worker is not None:
            data = worker.latest_jpeg()
            if data is not None:
                with self._lock:
                    self._latest_jpegs[cam_id] = data
                    self._last_frame_ts[cam_id] = time.time()
                return data
        with self._lock:
            return self._latest_jpegs.get(cam_id)

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for cam_id, info in self.slots.items():
            entry = dict(info)
            worker = self._workers.get(cam_id)
            if worker is not None:
                wst = worker.status()
                entry["status"] = "connected" if wst["connected"] else ("error" if wst["error"] else "connecting")
                entry["error"] = wst["error"]
                entry["fps"] = wst.get("fps", 0.0)
                if "center_depth_m" in wst:
                    entry["center_depth_m"] = wst["center_depth_m"]
            entry["has_frame"] = cam_id in self._latest_jpegs
            entry["last_frame_age_s"] = round(time.time() - self._last_frame_ts[cam_id], 2) if cam_id in self._last_frame_ts else -1.0
            out[cam_id] = entry
        return {
            "opencv_available": HAS_CV2,
            "realsense_sdk_available": HAS_REALSENSE,
            "slots": out,
        }

    def close(self) -> None:
        for w in self._workers.values():
            w.stop()
        self._workers.clear()
