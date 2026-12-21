"""Real Neural Model Hub for Kinesis (Apple Silicon MPS / CUDA / CPU).

Deploys & runs real local pretrained foundation models directly from disk:
  1. Vision-JEPA Frozen Backbone: `facebook/dinov2-small` (22M ViT-S/14 on MPS GPU)
     - Encodes live Dual-View Sim2Real OR Real Physical Camera RGB frames into 384-D latent tokens
     - Computes real 16x16 ViT spatial attention heatmaps and visual-latent surprise E_vis
     - Runs an online action-conditioned visual-latent predictor in 384-D DINOv2 space
  2. Open-Vocabulary Visual Grounding: `IDEA-Research/grounding-dino-tiny` (172M params)
     - Runs zero-shot open-vocabulary object grounding on real or simulated camera images
  3. Predictive Streaming ASR: `sahilmahendrakar/Earlybird-29M` (29M / 16.8 MB 4-bit Moonshine)
     - 80 ms incremental predictive speech-to-text with per-word confidence & lookahead word guesses
     - Drives sub-second Act-Before-Finish pre-attention & mid-word E-Stop barge-in (English)
  5. Trained Visuomotor World Model: `kinesis/jepa-v2-roll-ztcta` (Kinesis-JEPA v2)
     - Roll-JEPA 4x4 temporally factorized BPTT rollout + ZT-CTA centered tangent verb alignment
     - Hot-swaps out the naive online linear visual predictor for real multi-step Surprise E_t & visual action chunks

Gracefully degrades if run in a plain Python environment without PyTorch/Transformers.
"""

from __future__ import annotations

import base64
import io
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .vision_sync import VisionSync
from .world_mpc import linearize

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _decode_rgb_image(img_input: Any) -> Optional["Image.Image"]:
    if not HAS_PIL:
        return None
    if isinstance(img_input, Image.Image):
        return img_input.convert("RGB")
    if isinstance(img_input, np.ndarray):
        arr = img_input
        if arr.ndim == 3 and arr.shape[2] == 3:
            return Image.fromarray(arr.astype(np.uint8), mode="RGB")
        return None
    if isinstance(img_input, bytes):
        return Image.open(io.BytesIO(img_input)).convert("RGB")
    if isinstance(img_input, str):
        raw = img_input.split(",", 1)[1] if "," in img_input else img_input
        return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
    return None


class ManagedEarlybirdStream:
    """Thread-safe Earlybird-29M incremental streaming handle linked to RealModelHub telemetry."""

    def __init__(self, hub: "RealModelHub", stream: Any, guess: int = 2) -> None:
        self._hub = hub
        self._stream = stream
        self.guess = guess
        self.active = True
        self.last_text = ""

    def reset(self) -> None:
        with self._hub._earlybird_lock:
            self._stream.reset()
        self.last_text = ""
        self.active = True

    def feed_float32(self, samples: np.ndarray, sample_rate: int = 16000) -> List[Dict[str, Any]]:
        from .earlybird_asr import resample_audio

        arr = resample_audio(samples, sample_rate, 16000)
        if len(arr) == 0:
            return []
        t0 = time.perf_counter()
        with self._hub._earlybird_lock:
            updates = self._stream.feed(arr, coalesce=(len(arr) >= 2560))
        total_ms = (time.perf_counter() - t0) * 1000.0
        if not updates:
            return []
        per_step_ms = total_ms / max(len(updates), 1)
        st = self._hub.models_status["earlybird_29m"]
        st["inference_ms"] = round(per_step_ms, 1)
        st["steps"] = int(st.get("steps", 0)) + len(updates)

        results: List[Dict[str, Any]] = []
        for u in updates:
            d = u.to_dict()
            d["engine"] = "earlybird_29m"
            d["step_ms"] = round(per_step_ms, 1)
            d["final"] = False
            results.append(d)
        last = results[-1]
        self.last_text = last["text"]
        self._hub.latest_asr_stream = dict(last)
        return results

    def feed_pcm16_b64(self, pcm16_b64: str, sample_rate: int = 16000) -> List[Dict[str, Any]]:
        if not pcm16_b64:
            return []
        from .earlybird_asr import pcm16_bytes_to_float32

        raw = base64.b64decode(pcm16_b64.split(",", 1)[-1])
        arr = pcm16_bytes_to_float32(raw, sample_rate=sample_rate)
        return self.feed_float32(arr, sample_rate=16000)

    def finish(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        with self._hub._earlybird_lock:
            u = self._stream.finish()
        ms = (time.perf_counter() - t0) * 1000.0
        d = u.to_dict()
        d["engine"] = "earlybird_29m"
        d["step_ms"] = round(ms, 1)
        d["final"] = True
        self.active = False
        self.last_text = d["text"]
        st = self._hub.models_status["earlybird_29m"]
        if ms > 0.1:
            st["inference_ms"] = round(ms, 1)
        if d["text"]:
            st["utterances"] = int(st.get("utterances", 0)) + 1
        self._hub.latest_asr_stream = dict(d)
        return d


class RealModelHub:
    """Thread-safe deployment manager for local Vision-JEPA, Grounding-DINO, Earlybird-29M, and Whisper."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mps_lock = threading.Lock()
        self._earlybird_lock = threading.Lock()
        self.device = "cpu"
        if HAS_TORCH:
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"

        # Model handles
        self._dinov2 = None
        self._gd_proc = None
        self._gd_model = None
        self._earlybird = None
        self._whisper = None
        self._jepa_v2 = None
        self._jepa_v2_meta: Dict[str, Any] = {}
        self.vision_sync = VisionSync()
        self._pos_xy_16: Optional[Tuple[Any, Any]] = None

        # Live deployment metadata
        self.models_status: Dict[str, Dict[str, Any]] = {
            "dinov2_jepa": {
                "model_id": "facebook/dinov2-small",
                "role": "Vision-JEPA Frozen Backbone (ViT-S/14 · 384D + 64D KP)",
                "params": "22M",
                "device": self.device,
                "status": "unloaded",
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "frames_encoded": 0,
                "error": "",
            },
            "kinesis_jepa_v2": {
                "model_id": "kinesis/jepa-v2-roll-ztcta",
                "role": "Trained Visuomotor JEPA v2 (Roll-BPTT 4x4 + ZT-CTA + Surprise)",
                "params": "5.2M",
                "device": self.device,
                "status": "unloaded",
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "rollouts": 0,
                "rollout_cos16": 0.0,
                "surprise_auc": 0.0,
                "verb_reversal_pct": 0.0,
                "error": "",
            },
            "grounding_dino": {
                "model_id": "IDEA-Research/grounding-dino-tiny",
                "role": "Open-Vocabulary Visual Grounding (2D BBox)",
                "params": "172M",
                "device": "cpu",
                "status": "unloaded",
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "runs": 0,
                "error": "",
            },
            "earlybird_29m": {
                "model_id": "sahilmahendrakar/Earlybird-29M",
                "role": "Predictive Streaming ASR (4-bit Moonshine · 16.8MB · EN)",
                "params": "29M",
                "device": "cpu(4bit)",
                "status": "unloaded",
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "steps": 0,
                "utterances": 0,
                "error": "",
            },
            "faster_whisper": {
                "model_id": "Systran/faster-whisper-tiny",
                "role": "Multilingual Local ASR (CTranslate2 int8 · ZH/EN)",
                "params": "39M",
                "device": "cpu",
                "status": "unloaded",
                "load_ms": 0.0,
                "inference_ms": 0.0,
                "utterances": 0,
                "error": "",
            },
        }

        # Real 384-D DINOv2 Action-Conditioned Visual Latent Predictor state
        self._vis_dim = 384
        self._W_vis_act = np.zeros((self._vis_dim, 4), dtype=np.float32)
        self._last_vis_z: Dict[str, np.ndarray] = {}
        self._last_vis_pred: Dict[str, np.ndarray] = {}
        self._last_action = np.zeros(4, dtype=np.float32)

        # Latest live neural visual telemetry exposed to UI & JEPA
        self.latest_heatmaps: Dict[str, List[List[float]]] = {}
        self.latest_visual_surprise: Dict[str, float] = {"exo": 0.0, "wrist": 0.0}
        self.latest_cls_norm: float = 0.0
        self.latest_detections: Dict[str, List[Dict[str, Any]]] = {"exo": [], "wrist": []}
        self.latest_detect_prompt: str = "red mug. blue cube. green bottle. yellow glass. orange apple. hand."
        self.latest_detect_ts: float = 0.0
        self.latest_asr_stream: Dict[str, Any] = {
            "engine": "earlybird_29m",
            "text": "",
            "words": [],
            "guess": [],
            "audio_s": 0.0,
            "step_ms": 0.0,
            "final": True,
        }

    def start_background_preload(
        self,
        preload_grounding: bool = True,
        preload_whisper: bool = True,
        preload_earlybird: bool = True,
    ) -> None:
        """Load cached real models sequentially in ONE worker thread (avoids macOS Metal/PyTorch thread races)."""
        if not HAS_TORCH:
            for k in self.models_status:
                self.models_status[k]["status"] = "unavailable"
                self.models_status[k]["error"] = "PyTorch not installed in active Python environment (install torch for MPS/CUDA/CPU)"
            return

        def _sequential_loader() -> None:
            self.load_dinov2()
            self.load_jepa_v2()
            if preload_earlybird:
                self.load_earlybird()
            if preload_whisper:
                self.load_whisper()
            if preload_grounding:
                self.load_grounding_dino()

        threading.Thread(target=_sequential_loader, daemon=True).start()

    def load_dinov2(self) -> Dict[str, Any]:
        st = self.models_status["dinov2_jepa"]
        if st["status"] in ("loading", "ready"):
            return st
        st["status"] = "loading"
        st["error"] = ""
        t0 = time.perf_counter()
        try:
            from transformers import AutoModel
            with self._mps_lock:
                model = AutoModel.from_pretrained(st["model_id"], local_files_only=True)
                model = model.to(self.device).eval()
                # Warmup 1 pass on MPS so subsequent frames are fast
                dummy = torch.zeros(1, 3, 224, 224, device=self.device)
                with torch.no_grad():
                    _ = model(pixel_values=dummy)
                if self.device == "mps":
                    torch.mps.synchronize()
            with self._lock:
                self._dinov2 = model
            st["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            st["device"] = self.device
            st["status"] = "ready"
        except Exception as exc:
            st["status"] = "error"
            st["error"] = str(exc)[:180]
        return st

    def load_jepa_v2(self, ckpt_path: Optional[str] = None) -> Dict[str, Any]:
        """Load trained Kinesis-JEPA v3 (Sim+Real Cross-Embodiment) or v2 checkpoint for live hot-swap inference."""
        st = self.models_status["kinesis_jepa_v2"]
        if st["status"] in ("loading", "ready"):
            return st
        st["status"] = "loading"
        st["error"] = ""
        t0 = time.perf_counter()
        try:
            ckpt_dir = Path(__file__).resolve().parent.parent / "jepa_lab" / "checkpoints"
            if ckpt_path:
                path = Path(ckpt_path)
            elif (profile := os.environ.get("KINESIS_JEPA_PROFILE")) in ("v3_candidate", "v3_contrast"):
                path = ckpt_dir / f"{profile}.pt"
            elif (ckpt_dir / "kinesis_jepa_v3.pt").is_file():
                path = ckpt_dir / "kinesis_jepa_v3.pt"
            else:
                path = ckpt_dir / "kinesis_jepa_v2.pt"

            if not path.is_file():
                st["status"] = "unloaded"
                st["error"] = "Checkpoint not trained yet (run jepa_lab/train_v3.py or train_and_eval.py)"
                return st

            blob = torch.load(path, map_location="cpu", weights_only=path.name in {"v3_candidate.pt", "v3_contrast.pt"})
            if blob.get("version") == "v3" or blob.get("model_key") == "kinesis_jepa_v3":
                from jepa_lab.models_v3 import KinesisJEPAv3

                cfg_v3 = blob.get("config", {})
                model = KinesisJEPAv3(
                    blob["domain_stats"],
                    num_domains=int(cfg_v3.get("num_domains", 8)),
                    latent_dim=int(cfg_v3.get("latent_dim", 384)),
                    fiber_rank=int(cfg_v3.get("fiber_rank", 24)),
                    default_domain_id=int(cfg_v3.get("default_domain_id", 4)),
                )
                model.load_state_dict(blob["state_dict"], strict=True)
                with self._mps_lock:
                    model = model.to(self.device).eval()
                    dv = torch.zeros(1, 896, device=self.device)
                    dp = torch.zeros(1, 9, device=self.device)
                    with torch.no_grad():
                        _ = model.encode(dv, dp)
                    if self.device == "mps":
                        torch.mps.synchronize()
                with self._lock:
                    self._jepa_v2 = model
                    self._jepa_v2_meta = blob.get("eval_offline", {})
                ev = self._jepa_v2_meta
                real_avg = ev.get("real_robot_avg") or {}
                st["model_id"] = "kinesis/jepa-v3-sim-real"
                st["checkpoint"] = path.name
                st["stage"] = blob.get("stage")
                st["role"] = "Sim+Real Cross-Embodiment JEPA v3 (DROID+Austin+xArm+Taco+LIBERO+MT50)"
                st["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                st["device"] = self.device
                st["params"] = f"{model.count_params() / 1e6:.2f}M"
                st["rollout_cos16"] = float(real_avg.get("cos_t16", 0.0))
                st["surprise_auc"] = float(real_avg.get("surprise_auc", 0.0))
                st["verb_reversal_pct"] = float(ev.get("verb_reversal_acc_pct", 0.0))
                st["status"] = "ready"
                return st

            from jepa_lab.models import KinesisJEPAv2

            stats = blob["stats"]
            meta = blob.get("meta", {})
            model = KinesisJEPAv2(stats, num_tasks=max(8, len(meta.get("tasks", []))))
            model.load_state_dict(blob["state_dict"], strict=True)
            with self._mps_lock:
                model = model.to(self.device).eval()
                dv = torch.zeros(1, 896, device=self.device)
                dp = torch.zeros(1, 9, device=self.device)
                with torch.no_grad():
                    _ = model.encode(dv, dp)
                if self.device == "mps":
                    torch.mps.synchronize()
            with self._lock:
                self._jepa_v2 = model
                self._jepa_v2_meta = blob.get("eval_offline", {})
            st["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            st["device"] = self.device
            st["params"] = f"{model.count_params() / 1e6:.2f}M"
            ev = self._jepa_v2_meta
            st["rollout_cos16"] = float((ev.get("rollout_cos") or {}).get("t+16", 0.0))
            st["surprise_auc"] = float(ev.get("surprise_auc", 0.0))
            st["verb_reversal_pct"] = float(ev.get("verb_reversal_acc_pct", 0.0))
            st["status"] = "ready"
        except Exception as exc:
            st["status"] = "error"
            st["error"] = str(exc)[:180]
        return st

    def load_grounding_dino(self) -> Dict[str, Any]:
        st = self.models_status["grounding_dino"]
        if st["status"] in ("loading", "ready"):
            return st
        st["status"] = "loading"
        st["error"] = ""
        t0 = time.perf_counter()
        try:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            proc = AutoProcessor.from_pretrained(st["model_id"], local_files_only=True)
            # CPU is ultra-reliable for Deformable Attention in Grounding-DINO on macOS
            model = AutoModelForZeroShotObjectDetection.from_pretrained(
                st["model_id"], local_files_only=True
            ).to("cpu").eval()
            with self._lock:
                self._gd_proc = proc
                self._gd_model = model
            st["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            st["device"] = "cpu"
            st["status"] = "ready"
        except Exception as exc:
            st["status"] = "error"
            st["error"] = str(exc)[:180]
        return st

    def load_earlybird(self) -> Dict[str, Any]:
        """Load sahilmahendrakar/Earlybird-29M (16.8 MB 4-bit packed Moonshine streaming ASR)."""
        st = self.models_status["earlybird_29m"]
        if st["status"] in ("loading", "ready"):
            return st
        st["status"] = "loading"
        st["error"] = ""
        t0 = time.perf_counter()
        try:
            from .earlybird_asr import Earlybird

            with self._earlybird_lock:
                # 1 CPU thread eliminates PyTorch OpenMP futex spinlock thrashing on tiny [1,1,288]
                # streaming decoder matmuls (19ms/step @ 1 thread vs 6340ms/step @ 8 threads on macOS!)
                eb = Earlybird.from_pretrained(st["model_id"], threads=1)
                # Quick 240 ms silence warmup to warm JIT/kernel caches
                s = eb.stream(guess=2)
                s.feed(np.zeros(1280 * 3, dtype=np.float32), coalesce=True)
            with self._lock:
                self._earlybird = eb
            st["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            st["device"] = "cpu(4bit)"
            st["status"] = "ready"
        except Exception as exc:
            st["status"] = "error"
            st["error"] = str(exc)[:180]
        return st

    def create_earlybird_stream(self, guess: int = 2) -> Optional[ManagedEarlybirdStream]:
        """Create an independent incremental 80 ms Earlybird-29M stream session."""
        with self._lock:
            eb = self._earlybird
        if eb is None:
            return None
        return ManagedEarlybirdStream(self, eb.stream(guess=guess), guess=guess)

    def load_whisper(self) -> Dict[str, Any]:
        st = self.models_status["faster_whisper"]
        if st["status"] in ("loading", "ready"):
            return st
        st["status"] = "loading"
        st["error"] = ""
        t0 = time.perf_counter()
        try:
            from faster_whisper import WhisperModel
            model = WhisperModel(st["model_id"], device="cpu", compute_type="int8", cpu_threads=2, local_files_only=True)
            with self._lock:
                self._whisper = model
            st["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            st["device"] = "cpu(int8)"
            st["status"] = "ready"
        except Exception as exc:
            st["status"] = "error"
            st["error"] = str(exc)[:180]
        return st

    def _fuse_pair(self, model, sync, cam_id, capture, features):
        """Roll the preceding latent forward through the observed control interval."""
        with self._mps_lock, torch.no_grad():
            if sync is not self.vision_sync:
                return None
            pair = sync.pair(cam_id, capture, features, time.monotonic())
            if pair is None:
                return None
            vt = torch.from_numpy(pair.vector).unsqueeze(0).to(self.device)
            pt = torch.tensor([pair.sample.proprio], dtype=torch.float32, device=self.device)
            z = model.encode(vt, pt)
            surprise = 0.0
            if pair.actions and sync.model is model:
                pred = sync.latent
                actions = torch.tensor(pair.actions, dtype=torch.float32, device=self.device)
                for act, elapsed in zip(model.norm_action(actions).split(1), pair.intervals):
                    if model.model_key == "kinesis_jepa_v3":
                        pred = model.predict_1step(pred, act, dt=act.new_tensor([elapsed]))
                    else:
                        pred = model.predict_1step(pred, act)
                surprise = model.compute_visual_surprise(pred, z)
            if sync is not self.vision_sync or time.monotonic() - pair.sample.at > sync.MAX_AGE:
                sync.reason = "expired"
                return None
            sync.hint = None
            dt = sync.mpc_dt
            if dt is not None and pair.sample.source == "simulation" and time.monotonic() - pair.sample.at <= .25:
                sync.hint = linearize(model, vt, pt, z, pair.sample, dt)
            sync.model, sync.latent, sync.latest = model, z, pair
            sync.reason = "paired"
            return surprise, pair.info

    def encode_vision_jepa(
        self,
        cam_id: str,
        img_input: Any,
        last_action: Optional[List[float]] = None,
        sync: Optional[VisionSync] = None,
        capture=None,
    ) -> Optional[Dict[str, Any]]:
        """Run REAL facebook/dinov2-small ViT-S/14 on M3 Max MPS to extract 384D latent + 16x16 saliency."""
        if not HAS_TORCH or self._dinov2 is None:
            return None
        img = _decode_rgb_image(img_input)
        if img is None:
            return None

        t0 = time.perf_counter()
        resized = img.resize((224, 224), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        with self._lock:
            model = self._dinov2
        if model is None:
            return None

        with self._mps_lock:
            tensor = torch.from_numpy(arr).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = model(pixel_values=tensor)
                tokens = out.last_hidden_state[0]  # (257, 384): [CLS] + 16x16 patches
                cls_tok = F.normalize(tokens[0], dim=-1)
                patches = F.normalize(tokens[1:257], dim=-1)  # (256, 384)
                # Spatial saliency map: foreground objectness via deviation from border background + CLS affinity
                patch_grid = patches.reshape(16, 16, -1)
                border = torch.cat([patch_grid[0], patch_grid[-1], patch_grid[:, 0], patch_grid[:, -1]], dim=0)
                bg_proto = F.normalize(border.mean(dim=0), dim=-1)
                fg_salience = 1.0 - (patches @ bg_proto)
                cls_aff = (patches @ cls_tok).clamp(min=0.0)
                heat = (0.65 * fg_salience + 0.35 * cls_aff).reshape(16, 16)
                h_min, h_max = heat.min(), heat.max()
                heat_norm = ((heat - h_min) / (h_max - h_min + 1e-6)).cpu().numpy()
                z_vis = cls_tok.cpu().numpy().astype(np.float32)

                # Extract 64-D 2D spatial softmax keypoints for Kinesis-JEPA v2 (zero extra backbone cost!)
                if self._pos_xy_16 is None:
                    gx, gy = torch.meshgrid(
                        torch.linspace(-1.0, 1.0, 16, device=self.device),
                        torch.linspace(-1.0, 1.0, 16, device=self.device),
                        indexing="ij",
                    )
                    self._pos_xy_16 = (gx.reshape(1, 256), gy.reshape(1, 256))
                raw_patches = tokens[1:257, ::12].transpose(0, 1)  # (32, 256)
                attn_sp = F.softmax(raw_patches * 1.25, dim=-1)
                ex = (attn_sp * self._pos_xy_16[0]).sum(dim=-1)
                ey = (attn_sp * self._pos_xy_16[1]).sum(dim=-1)
                feat_448 = torch.cat([cls_tok, ex, ey], dim=-1).cpu().numpy().astype(np.float32)
            if self.device == "mps":
                torch.mps.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0

        # Hot-swapped Kinesis-JEPA v2 real trained 256-D visual latent + 1-step Surprise E_t
        act_vec = np.asarray(last_action[:4], dtype=np.float32) if last_action else self._last_action
        vis_surprise = 0.0
        pair_info = None
        with self._lock:
            jv2 = self._jepa_v2

        if jv2 is not None and sync is not None and capture is not None:
            t_j0 = time.perf_counter()
            score = self._fuse_pair(jv2, sync, cam_id, capture, feat_448)
            if score is not None:
                vis_surprise, pair_info = score
                jst = self.models_status["kinesis_jepa_v2"]
                jst["inference_ms"] = round((time.perf_counter() - t_j0) * 1000, 2)
                jst["rollouts"] = int(jst.get("rollouts", 0)) + 1

        if jv2 is None or sync is None:
            # Fallback: Online linear 384-D Visual-Latent Predictor when Kinesis-JEPA v2 is unloaded
            if cam_id in self._last_vis_pred and cam_id in self._last_vis_z:
                pred_norm = self._last_vis_pred[cam_id] / max(float(np.linalg.norm(self._last_vis_pred[cam_id])), 1e-6)
                cos_sim = float(np.clip(np.dot(pred_norm, z_vis), -1.0, 1.0))
                vis_surprise = float(np.sqrt(max(0.0, 1.0 - cos_sim)) * 1.45)
                err = z_vis - self._last_vis_pred[cam_id]
                self._W_vis_act += 0.05 * np.outer(err, self._last_action)
                self._W_vis_act *= 0.995
            self._last_vis_z[cam_id] = z_vis
            self._last_vis_pred[cam_id] = z_vis + self._W_vis_act @ act_vec
        self._last_action = act_vec

        heat_list = [[round(float(v), 3) for v in row] for row in heat_norm]
        self.latest_heatmaps[cam_id] = heat_list
        self.latest_visual_surprise[cam_id] = round(vis_surprise, 4)
        self.latest_cls_norm = round(float(np.linalg.norm(z_vis)), 3)

        st = self.models_status["dinov2_jepa"]
        st["inference_ms"] = round(ms, 1)
        st["frames_encoded"] += 1

        return {
            "cam_id": cam_id,
            "visual_surprise": round(vis_surprise, 4),
            "jepa_paired": pair_info is not None,
            "sync": pair_info,
            "inference_ms": round(ms, 1),
            "heatmap_16x16": heat_list,
            "embedding_dim": self._vis_dim,
        }

    def detect_grounding_dino(
        self,
        cam_id: str,
        img_input: Any,
        prompt: Optional[str] = None,
        box_threshold: float = 0.26,
        text_threshold: float = 0.22,
    ) -> Dict[str, Any]:
        """Run REAL IDEA-Research/grounding-dino-tiny open-vocabulary 2D grounding."""
        if not HAS_TORCH or self._gd_model is None or self._gd_proc is None:
            return {"ok": False, "error": "Grounding-DINO not loaded yet", "detections": []}
        img = _decode_rgb_image(img_input)
        if img is None:
            return {"ok": False, "error": "Invalid image", "detections": []}

        text_prompt = (prompt or self.latest_detect_prompt).strip().lower()
        if not text_prompt.endswith("."):
            text_prompt += "."
        self.latest_detect_prompt = text_prompt

        t0 = time.perf_counter()
        w, h = img.size
        with self._lock:
            proc = self._gd_proc
            model = self._gd_model

        inputs = proc(images=img, text=text_prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)

        # transformers 5.x compatible post-processing
        try:
            results = proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(h, w)],
            )[0]
        except TypeError:
            results = proc.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[(h, w)],
            )[0]

        dets: List[Dict[str, Any]] = []
        boxes = results["boxes"].tolist()
        scores = results["scores"].tolist()
        labels = results.get("text_labels") or results.get("labels") or []
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box
            dets.append(
                {
                    "label": str(label).strip(),
                    "score": round(float(score), 3),
                    "box_norm": [
                        round(max(0.0, x1 / w), 4),
                        round(max(0.0, y1 / h), 4),
                        round(min(1.0, x2 / w), 4),
                        round(min(1.0, y2 / h), 4),
                    ],
                }
            )
        dets.sort(key=lambda d: d["score"], reverse=True)
        dets = dets[:12]

        ms = (time.perf_counter() - t0) * 1000.0
        st = self.models_status["grounding_dino"]
        st["inference_ms"] = round(ms, 1)
        st["runs"] += 1

        self.latest_detections[cam_id] = dets
        self.latest_detect_ts = time.time()
        return {
            "ok": True,
            "cam_id": cam_id,
            "prompt": text_prompt,
            "inference_ms": round(ms, 1),
            "detections": dets,
        }

    def transcribe_earlybird_wav(self, audio_bytes: bytes, sample_rate: int = 16000) -> Dict[str, Any]:
        """Run REAL on-device sahilmahendrakar/Earlybird-29M transcription on WAV/PCM audio bytes."""
        with self._lock:
            eb = self._earlybird
        if eb is None:
            return {"ok": False, "engine": "earlybird_29m", "error": "Earlybird-29M not loaded yet", "text": ""}
        t0 = time.perf_counter()
        try:
            from .earlybird_asr import decode_audio_bytes

            samples = decode_audio_bytes(audio_bytes, sample_rate=sample_rate)
            if len(samples) == 0:
                return {"ok": False, "engine": "earlybird_29m", "error": "Empty audio payload", "text": ""}
            with self._earlybird_lock:
                upd = eb.transcribe_with_details(samples, sr=16000)
            ms = (time.perf_counter() - t0) * 1000.0
            st = self.models_status["earlybird_29m"]
            st["inference_ms"] = round(ms, 1)
            st["utterances"] = int(st.get("utterances", 0)) + 1
            d = upd.to_dict()
            d.update(
                {
                    "ok": True,
                    "engine": "earlybird_29m",
                    "language": "en",
                    "inference_ms": round(ms, 1),
                    "final": True,
                }
            )
            self.latest_asr_stream = {
                "engine": "earlybird_29m",
                "text": d["text"],
                "words": d["words"],
                "guess": d["guess"],
                "audio_s": d["audio_s"],
                "step_ms": round(ms, 1),
                "final": True,
            }
            return d
        except Exception as exc:
            return {"ok": False, "engine": "earlybird_29m", "error": str(exc)[:160], "text": ""}

    def transcribe_whisper_pcm_partial(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Low-latency in-memory interim Faster-Whisper transcription for live ZH/EN streaming partials."""
        if self._whisper is None or not pcm_bytes:
            return {"ok": False, "engine": "faster_whisper", "text": "", "final": False}
        t0 = time.perf_counter()
        try:
            from .earlybird_asr import pcm16_bytes_to_float32
            from .voice_duplex import EmbodiedASRNormalizer, WHISPER_INITIAL_PROMPT_ZH

            samples = pcm16_bytes_to_float32(pcm_bytes, sample_rate=sample_rate)
            if len(samples) < 3200:  # < 200 ms
                return {"ok": True, "engine": "faster_whisper", "text": "", "final": False, "inference_ms": 0.0}
            # Only decode the most recent 6.0 s for bounded streaming partial latency
            if len(samples) > 16000 * 6:
                samples = samples[-16000 * 6 :]
            prompt = WHISPER_INITIAL_PROMPT_ZH if (not language or str(language).lower().startswith("zh")) else None
            with self._lock:
                model = self._whisper
            segments, info = model.transcribe(
                samples,
                language=language,
                beam_size=1,
                vad_filter=True,
                initial_prompt=prompt,
                condition_on_previous_text=False,
            )
            raw_text = "".join(seg.text for seg in segments).strip()
            text = EmbodiedASRNormalizer.normalize(raw_text, source="faster_whisper")
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "engine": "faster_whisper",
                "text": text,
                "raw_text": raw_text,
                "language": getattr(info, "language", language or "auto"),
                "inference_ms": ms,
                "audio_s": round(len(samples) / 16000.0, 3),
                "final": False,
            }
        except Exception as exc:
            return {"ok": False, "engine": "faster_whisper", "error": str(exc)[:160], "text": "", "final": False}

    def transcribe_whisper_wav(self, audio_bytes: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """Run REAL on-device Systran/faster-whisper-tiny transcription on WAV/PCM/WebM bytes."""
        if self._whisper is None:
            return {"ok": False, "engine": "faster_whisper", "error": "Faster-Whisper not loaded yet", "text": ""}
        t0 = time.perf_counter()
        tmp_path = None
        try:
            from .earlybird_asr import decode_audio_bytes
            from .voice_duplex import EmbodiedASRNormalizer, WHISPER_INITIAL_PROMPT_ZH

            prompt = WHISPER_INITIAL_PROMPT_ZH if (not language or str(language).lower().startswith("zh")) else None
            audio_input: Any = None
            # Fast zero-disk path for WAV/FLAC/PCM16 bytes
            if audio_bytes[:4] in (b"RIFF", b"fLaC", b"OggS"):
                arr = decode_audio_bytes(audio_bytes, sample_rate=16000)
                if len(arr) > 0:
                    audio_input = arr
            if audio_input is None:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(audio_bytes)
                    tmp_path = tf.name
                audio_input = tmp_path

            with self._lock:
                model = self._whisper
            segments, info = model.transcribe(
                audio_input,
                language=language,
                beam_size=2,
                vad_filter=True,
                initial_prompt=prompt,
                condition_on_previous_text=False,
            )
            raw_text = "".join(seg.text for seg in segments).strip()
            text = EmbodiedASRNormalizer.normalize(raw_text, source="faster_whisper")
            ms = (time.perf_counter() - t0) * 1000.0
            st = self.models_status["faster_whisper"]
            st["inference_ms"] = round(ms, 1)
            st["utterances"] += 1
            return {
                "ok": True,
                "engine": "faster_whisper",
                "text": text,
                "raw_text": raw_text,
                "language": getattr(info, "language", language or "auto"),
                "inference_ms": round(ms, 1),
            }
        except Exception as exc:
            return {"ok": False, "engine": "faster_whisper", "error": str(exc)[:160], "text": ""}
        finally:
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        engine: str = "auto",
        language: Optional[str] = None,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """Unified local ASR router across Earlybird-29M (predictive EN) and Faster-Whisper (ZH/EN)."""
        eng = (engine or "auto").strip().lower()
        lang = (language or "").strip().lower()
        if eng in ("earlybird", "earlybird_29m"):
            return self.transcribe_earlybird_wav(audio_bytes, sample_rate=sample_rate)
        if eng in ("whisper", "faster_whisper"):
            return self.transcribe_whisper_wav(audio_bytes, language=language)
        # Auto mode: Chinese or explicit non-English -> Faster-Whisper; else prefer Earlybird-29M
        if lang and not lang.startswith("en"):
            if self._whisper is not None:
                return self.transcribe_whisper_wav(audio_bytes, language=language)
        if self._earlybird is not None:
            return self.transcribe_earlybird_wav(audio_bytes, sample_rate=sample_rate)
        if self._whisper is not None:
            return self.transcribe_whisper_wav(audio_bytes, language=language)
        return {"ok": False, "engine": "none", "error": "No local ASR model ready yet", "text": ""}

    def predict_jepa_v2(
        self,
        instruction: str,
        opposite_instruction: Optional[str] = None,
        proprio_9d: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Run live Kinesis-JEPA v2 ZT-CTA goal synthesis + 16-step Roll-BPTT action chunk prediction."""
        with self._lock:
            jv2 = self._jepa_v2
            gd_proc = self._gd_proc
            gd_model = self._gd_model
        if jv2 is None:
            return {"ok": False, "error": "Kinesis-JEPA v2 not loaded yet"}
        if gd_proc is None or gd_model is None:
            return {"ok": False, "error": "Grounding-DINO text backbone not loaded yet"}

        sync = self.vision_sync
        pair = sync.latest
        if pair is None or sync.model is not jv2 or time.monotonic() - pair.sample.at > sync.MAX_AGE:
            return {"ok": False, "error": "Fresh synchronized exo/wrist observation required"}
        try:
            pro9 = np.asarray(pair.sample.proprio if proprio_9d is None else proprio_9d, dtype=np.float32)
            if pro9.shape != (9,) or not np.isfinite(pro9).all():
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            return {"ok": False, "error": "Expected nine finite proprio values"}
        dual_896 = pair.vector

        t0 = time.perf_counter()
        texts = [instruction.strip()]
        if opposite_instruction and opposite_instruction.strip():
            texts.append(opposite_instruction.strip())
        inp = gd_proc.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = gd_model.model.text_backbone(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            t_emb = F.normalize((out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0), dim=-1)

        with self._mps_lock:
            with torch.no_grad():
                vt = torch.from_numpy(dual_896).unsqueeze(0).to(self.device)
                pt = torch.from_numpy(pro9).unsqueeze(0).to(self.device)
                e1 = t_emb[0:1].to(self.device)
                z_t = jv2.encode(vt, pt)
                z_goal, m_hat = jv2.synthesize_goal_latent(z_t, e1)
                # Independent API probes must not carry latent state across requests.
                options = {"use_latent_coasting": False} if hasattr(jv2, "reset_coasting") else {}
                a_norm = jv2.predict_action_chunk(vt, pt, e1, **options)
                a_real = jv2.denorm_action(a_norm)[0].cpu().numpy()
                rollout = jv2.rollout_latent(z_t, a_norm)
                cos_to_goal = float(F.cosine_similarity(rollout[-1], z_goal, dim=-1).item())
                rev_cos = None
                if t_emb.shape[0] > 1:
                    _, m_opp = jv2.synthesize_goal_latent(z_t, t_emb[1:2].to(self.device))
                    rev_cos = round(float(F.cosine_similarity(m_hat, m_opp, dim=-1).item()), 4)
            if self.device == "mps":
                torch.mps.synchronize()

        if self.vision_sync is not sync or time.monotonic() - pair.sample.at > sync.MAX_AGE:
            return {"ok": False, "error": "Observation expired during prediction"}
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        st = self.models_status["kinesis_jepa_v2"]
        st["inference_ms"] = ms
        st["rollouts"] = int(st.get("rollouts", 0)) + 1
        return {
            "ok": True,
            "model": "kinesis_jepa_v3" if jv2.model_key == "kinesis_jepa_v3" else "kinesis_jepa_v2",
            "sync": pair.info,
            "proprio_source": pair.sample.source if proprio_9d is None else "override",
            "instruction": texts[0],
            "opposite_instruction": texts[1] if len(texts) > 1 else None,
            "tangent_norm": round(float(m_hat.norm(dim=-1).item()), 4),
            "rollout_goal_cos": round(cos_to_goal, 4),
            "opposite_tangent_cos": rev_cos,
            "first_action_7d": [round(float(v), 4) for v in a_real[0].tolist()],
            "chunk_steps": int(a_real.shape[0]),
            "inference_ms": ms,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "vision_sync": self.vision_sync.snapshot(),
            "torch_available": HAS_TORCH,
            "device": self.device,
            "models": self.models_status,
            "visual_surprise": dict(self.latest_visual_surprise),
            "heatmaps": self.latest_heatmaps,
            "detections": self.latest_detections,
            "detect_prompt": self.latest_detect_prompt,
            "asr_stream": self.latest_asr_stream,
        }
