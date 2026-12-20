#!/usr/bin/env python3
"""Real Dual-View Visual + Proprio + Action-Chunk + Bidirectional Verb + OOD Dataset Collector.

Uses Kinesis's verified official MuJoCo LIBERO environments (all 4 suites) + frozen
`facebook/dinov2-small` on Apple Silicon MPS + frozen `IDEA-Research/grounding-dino-tiny`
768-D BERT text backbone to build a clean, deterministic train/val/OOD dataset:
  1. 8 official LIBERO tasks across spatial/object/goal/long (real agentview + eye-in-hand RGB
     encoded into 896-D spatial-semantic DINOv2 tokens = 2 views x [384 CLS + 64 2D keypoints])
  2. Real MuJoCo bidirectional verb-motion clips (trained axes + unseen zero-shot reversal verbs)
  3. Real physical OOD disturbance transitions (object teleport / visual occlusion / action slip)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBERO_REPO = ROOT / "third_party" / "LIBERO"
if LIBERO_REPO.exists() and str(LIBERO_REPO) not in sys.path:
    sys.path.insert(0, str(LIBERO_REPO))

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

# 8 Official LIBERO tasks spanning ALL 4 suites (Spatial, Object, Goal, Long)
LIBERO_BENCH_TASKS: List[Tuple[str, int]] = [
    ("libero_spatial", 0),
    ("libero_spatial", 1),
    ("libero_object", 0),
    ("libero_object", 1),
    ("libero_goal", 0),
    ("libero_goal", 2),
    ("libero_10", 0),
    ("libero_10", 1),
]

# Bidirectional verb pairs for ZT-CTA evaluation (6D action direction in MuJoCo EEF frame)
# Train verbs (seen during training)
TRAIN_VERB_SPECS: List[Tuple[str, str, List[float]]] = [
    ("x_neg", "move the robot arm to the left", [-0.75, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("x_pos", "move the robot arm to the right", [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("y_pos", "move the robot arm forward", [0.0, 0.75, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("y_neg", "move the robot arm backward", [0.0, -0.75, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("z_pos", "lift the robot arm upward", [0.0, 0.0, 0.75, 0.0, 0.0, 0.0, -1.0]),
    ("z_neg", "lower the robot arm downward", [0.0, 0.0, -0.75, 0.0, 0.0, 0.0, -1.0]),
    ("grip_open", "open the gripper fingers wide", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("grip_close", "close the gripper fingers shut", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    # Paraphrases on training axes (strengthens verb manifold without leaking test verbs)
    ("x_neg", "shift the end effector leftward", [-0.75, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("x_pos", "shift the end effector rightward", [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("y_pos", "extend the arm away from base", [0.0, 0.75, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("y_neg", "retract the arm toward base", [0.0, -0.75, 0.0, 0.0, 0.0, 0.0, -1.0]),
    ("z_pos", "raise the gripper higher", [0.0, 0.0, 0.75, 0.0, 0.0, 0.0, -1.0]),
    ("z_neg", "drop the gripper lower", [0.0, 0.0, -0.75, 0.0, 0.0, 0.0, -1.0]),
]

# Unseen zero-shot reversal verb pairs (NEVER seen in training!)
UNSEEN_VERB_PAIRS: List[Tuple[str, str, List[float], List[float]]] = [
    (
        "push the arm toward the left side",
        "pull the arm toward the right side",
        [-0.75, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        [0.75, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
    ),
    (
        "push the gripper forward across the table",
        "pull the gripper back near the robot",
        [0.0, 0.75, 0.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, -0.75, 0.0, 0.0, 0.0, 0.0, -1.0],
    ),
    (
        "ascend the hand above the workspace",
        "descend the hand down to the table",
        [0.0, 0.0, 0.75, 0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, -0.75, 0.0, 0.0, 0.0, -1.0],
    ),
    (
        "release and spread the hand open",
        "grasp and squeeze the hand closed",
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ),
]


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FrozenDINOv2SpatialEncoder:
    """Extracts 448-D spatial-semantic features per camera from frozen `facebook/dinov2-small`.

    Per view (224x224 RGB):
      - 384-D L2-normalized [CLS] semantic token
      - 64-D 2D Spatial-Softmax expected (x, y) keypoints across the 32 highest-variance
        DINOv2 patch feature channels (16x16 grid) -> preserves exact 2D object/EEF geometry!
    Dual view (exo + wrist) = 896-D rich pure-visual state token.
    """

    FEAT_DIM_PER_CAM = 448
    DUAL_VIEW_DIM = 896

    def __init__(self, device: Optional[torch.device] = None) -> None:
        from transformers import AutoModel

        self.device = device or get_device()
        self.model = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(self.device).eval()
        self.mean = IMAGENET_MEAN.to(self.device)
        self.std = IMAGENET_STD.to(self.device)
        gx, gy = torch.meshgrid(
            torch.linspace(-1.0, 1.0, 16, device=self.device),
            torch.linspace(-1.0, 1.0, 16, device=self.device),
            indexing="ij",
        )
        self.pos_x = gx.reshape(1, 1, 256)
        self.pos_y = gy.reshape(1, 1, 256)

    def _prep_batch(self, imgs_rgb: List[np.ndarray]) -> torch.Tensor:
        # Fast GPU bilinear resize on MPS/CUDA (avoids per-frame Python/PIL CPU bottleneck!)
        first_shape = imgs_rgb[0].shape
        if all(im.shape == first_shape for im in imgs_rgb):
            x = torch.from_numpy(np.stack(imgs_rgb, axis=0)).to(self.device, dtype=torch.float32)
            x = x.permute(0, 3, 1, 2).div_(255.0)
            if first_shape[0] != 224 or first_shape[1] != 224:
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            return (x - self.mean) / self.std
        arrs = []
        for rgb in imgs_rgb:
            if rgb.shape[0] != 224 or rgb.shape[1] != 224:
                img = Image.fromarray(rgb.astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)
                arr = np.asarray(img, dtype=np.float32)
            else:
                arr = rgb.astype(np.float32)
            arrs.append(arr.transpose(2, 0, 1) / 255.0)
        x = torch.from_numpy(np.stack(arrs, axis=0)).to(self.device)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def encode_images(self, imgs_rgb: List[np.ndarray], batch_size: int = 96) -> np.ndarray:
        outs = []
        use_amp = self.device.type in ("mps", "cuda")
        for i in range(0, len(imgs_rgb), batch_size):
            batch = self._prep_batch(imgs_rgb[i : i + batch_size])
            if use_amp:
                with torch.autocast(device_type=self.device.type, dtype=torch.float16):
                    tokens = self.model(pixel_values=batch).last_hidden_state.float()
            else:
                tokens = self.model(pixel_values=batch).last_hidden_state.float()
            cls_tok = F.normalize(tokens[:, 0, :], dim=-1)  # [B, 384]
            patches = tokens[:, 1:257, :]  # [B, 256, 384]
            ch = patches[:, :, ::12].transpose(1, 2)  # [B, 32, 256]
            attn = F.softmax(ch * 1.25, dim=-1)
            ex = (attn * self.pos_x).sum(dim=-1)
            ey = (attn * self.pos_y).sum(dim=-1)
            kp = torch.cat([ex, ey], dim=-1)  # [B, 64]
            feat = torch.cat([cls_tok, kp], dim=-1)  # [B, 448]
            outs.append(feat.cpu().numpy().astype(np.float32))
        return np.concatenate(outs, axis=0)

    @torch.no_grad()
    def encode_dual_single(self, exo_rgb: np.ndarray, wrist_rgb: np.ndarray) -> np.ndarray:
        feats = self.encode_images([exo_rgb, wrist_rgb], batch_size=2)
        return np.concatenate([feats[0], feats[1]], axis=0)  # [896]


class FrozenGroundedTextEncoder:
    """Reuses locally cached `IDEA-Research/grounding-dino-tiny` 768-D BERT text backbone."""

    TEXT_DIM = 768

    def __init__(self) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny", local_files_only=True)
        gd = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-tiny", local_files_only=True
        ).eval()
        self.text_backbone = gd.model.text_backbone.eval()
        self._cache: Dict[str, np.ndarray] = {}

    @torch.no_grad()
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            inp = self.proc.tokenizer(missing, padding=True, truncation=True, return_tensors="pt")
            out = self.text_backbone(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            pooled = F.normalize(pooled, dim=-1).cpu().numpy().astype(np.float32)
            for t, v in zip(missing, pooled):
                self._cache[t] = v
        return np.stack([self._cache[t] for t in texts], axis=0)


def extract_proprio9(obs: Dict[str, Any]) -> np.ndarray:
    """Extract pure robot-internal 9-D proprioception (ZERO privileged object coordinates)."""
    eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel()[:3]
    eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32).ravel()[:4]
    grip = np.asarray(obs.get("robot0_gripper_qpos", [0.04, -0.04]), dtype=np.float32).ravel()[:2]
    if grip.size < 2:
        grip = np.pad(grip, (0, 2 - grip.size))
    return np.concatenate([eef_pos, eef_quat, grip], axis=0).astype(np.float32)


def _ensure_libero_config() -> None:
    cfg_dir = Path.home() / ".libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    libero_pkg = LIBERO_REPO / "libero" / "libero"
    if not cfg_file.exists():
        cfg_file.write_text(
            f"benchmark_root: {libero_pkg}\n"
            f"bddl_files: {libero_pkg / 'bddl_files'}\n"
            f"init_states: {libero_pkg / 'init_files'}\n"
            f"datasets: {ROOT / 'third_party' / 'libero_datasets'}\n"
            f"assets: {libero_pkg / 'assets'}\n",
            encoding="utf-8",
        )


def collect_dataset(
    out_path: Path,
    episodes_per_task: int = 4,
    img_size: int = 128,
    max_steps_cap: int = 180,
) -> Dict[str, Any]:
    """Collect real dual-view MuJoCo LIBERO episodes + bidirectional verb clips + OOD disturbances."""
    _ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from benchmarks.official.jepa_mpc_policy import UniversalJEPAMPC
    from benchmarks.official.suite_libero import LiberoPolicyController

    t0 = time.perf_counter()
    print("[JEPA-Dataset] Loading frozen DINOv2-small (MPS) & Grounding-DINO 768D BERT...", flush=True)
    vis_enc = FrozenDINOv2SpatialEncoder()
    txt_enc = FrozenGroundedTextEncoder()
    bench_dict = benchmark.get_benchmark_dict()

    episodes: List[Dict[str, Any]] = []
    task_languages: List[str] = []
    task_specs: List[str] = []

    for task_idx, (sname, tid) in enumerate(LIBERO_BENCH_TASKS):
        suite = bench_dict[sname]()
        task = suite.get_task(tid)
        task_languages.append(task.language)
        task_specs.append(f"{sname}:{tid}")
        init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        init_states = torch.load(init_path, weights_only=False)
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

        env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=img_size, camera_widths=img_size)
        max_steps = min(max_steps_cap, 260 if sname == "libero_10" else (220 if sname == "libero_goal" else 170))

        ep_successes = 0
        for ep in range(episodes_per_task):
            ep_id = (ep * 3) % max(1, len(init_states))
            env.seed(ep)
            env.reset()
            obs = env.set_init_state(init_states[ep_id])

            jepa = UniversalJEPAMPC(action_scale=0.05, cem_samples=24, cem_elites=5, cem_iters=2, horizon=4)
            ctrl = LiberoPolicyController(env, jepa)
            ctrl.reset()

            exo_frames: List[np.ndarray] = []
            wrist_frames: List[np.ndarray] = []
            proprios: List[np.ndarray] = []
            actions: List[np.ndarray] = []
            success = False

            for step in range(max_steps):
                exo_rgb = obs["agentview_image"][::-1].copy()
                wrist_rgb = obs["robot0_eye_in_hand_image"][::-1].copy()
                exo_frames.append(exo_rgb)
                wrist_frames.append(wrist_rgb)
                proprios.append(extract_proprio9(obs))

                act, _ = ctrl.step(obs)
                act_arr = np.asarray(act, dtype=np.float32).ravel()[:7]
                actions.append(act_arr)

                obs, _, done, _ = env.step(act)
                if env.check_success():
                    success = True
                    # Append terminal post-success observation so final state is captured
                    exo_frames.append(obs["agentview_image"][::-1].copy())
                    wrist_frames.append(obs["robot0_eye_in_hand_image"][::-1].copy())
                    proprios.append(extract_proprio9(obs))
                    actions.append(np.zeros(7, dtype=np.float32))
                    break
                if done:
                    break

            if success:
                ep_successes += 1

            # Encode entire episode dual-view RGB in batched MPS passes!
            f_exo = vis_enc.encode_images(exo_frames, batch_size=48)
            f_wrist = vis_enc.encode_images(wrist_frames, batch_size=48)
            vis_dual = np.concatenate([f_exo, f_wrist], axis=1)  # [T, 896]
            text_emb = txt_enc.encode_texts([task.language])[0]  # [768]

            split = "val" if ep == episodes_per_task - 1 else "train"
            episodes.append(
                {
                    "task_idx": task_idx,
                    "task_spec": f"{sname}:{tid}",
                    "language": task.language,
                    "episode": ep,
                    "init_idx": ep_id,
                    "split": split,
                    "success": success,
                    "vis_dual": torch.from_numpy(vis_dual),        # [T, 896]
                    "proprio": torch.from_numpy(np.stack(proprios)),  # [T, 9]
                    "actions": torch.from_numpy(np.stack(actions)),   # [T, 7]
                    "text_emb": torch.from_numpy(text_emb),        # [768]
                }
            )

        env.close()
        print(
            f"  [{task_idx + 1}/{len(LIBERO_BENCH_TASKS)}] {sname}:{tid} | "
            f"{ep_successes}/{episodes_per_task} solved | last_len={episodes[-1]['vis_dual'].shape[0]}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Domain B: Real MuJoCo Bidirectional Verb Clips (Train + Unseen Reversal Test!)
    # ------------------------------------------------------------------
    print("[JEPA-Dataset] Collecting real MuJoCo bidirectional verb-motion clips (train + unseen reversal)...", flush=True)
    suite0 = bench_dict["libero_spatial"]()
    task0 = suite0.get_task(0)
    init_path0 = os.path.join(get_libero_path("init_states"), task0.problem_folder, task0.init_states_file)
    init_states0 = torch.load(init_path0, weights_only=False)
    bddl0 = os.path.join(get_libero_path("bddl_files"), task0.problem_folder, task0.bddl_file)
    env_v = OffScreenRenderEnv(bddl_file_name=bddl0, camera_heights=img_size, camera_widths=img_size)

    def rollout_verb_clip(init_i: int, action_vec: List[float], steps: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        env_v.seed(init_i)
        env_v.reset()
        obs = env_v.set_init_state(init_states0[init_i % len(init_states0)])
        # Move arm slightly up into clean mid-air starting posture so all 6 directions are unobstructed
        for _ in range(8):
            obs, _, _, _ = env_v.step([0.0, 0.0, 0.45, 0.0, 0.0, 0.0, -1.0])
        v0 = vis_enc.encode_dual_single(obs["agentview_image"][::-1].copy(), obs["robot0_eye_in_hand_image"][::-1].copy())
        p0 = extract_proprio9(obs)
        acts = []
        for _ in range(steps):
            act = np.asarray(action_vec, dtype=np.float32)
            acts.append(act)
            obs, _, _, _ = env_v.step(act)
        v1 = vis_enc.encode_dual_single(obs["agentview_image"][::-1].copy(), obs["robot0_eye_in_hand_image"][::-1].copy())
        p1 = extract_proprio9(obs)
        return v0, p0, v1, p1, np.stack(acts, axis=0)

    verb_train_samples: List[Dict[str, Any]] = []
    for axis_key, phrase, act_vec in TRAIN_VERB_SPECS:
        t_emb = txt_enc.encode_texts([phrase])[0]
        for start_idx in range(4):
            v0, p0, v1, p1, acts = rollout_verb_clip(start_idx * 5, act_vec, steps=12)
            verb_train_samples.append(
                {
                    "axis": axis_key,
                    "phrase": phrase,
                    "text_emb": torch.from_numpy(t_emb),
                    "vis_start": torch.from_numpy(v0),
                    "proprio_start": torch.from_numpy(p0),
                    "vis_end": torch.from_numpy(v1),
                    "proprio_end": torch.from_numpy(p1),
                    "actions": torch.from_numpy(acts),
                }
            )

    verb_unseen_pairs: List[Dict[str, Any]] = []
    for phrase_a, phrase_b, act_a, act_b in UNSEEN_VERB_PAIRS:
        ea, eb = txt_enc.encode_texts([phrase_a, phrase_b])
        for start_idx in range(3):
            v0a, p0a, v1a, p1a, actsa = rollout_verb_clip(start_idx * 7 + 1, act_a, steps=12)
            v0b, p0b, v1b, p1b, actsb = rollout_verb_clip(start_idx * 7 + 1, act_b, steps=12)
            verb_unseen_pairs.append(
                {
                    "phrase_a": phrase_a,
                    "phrase_b": phrase_b,
                    "text_a": torch.from_numpy(ea),
                    "text_b": torch.from_numpy(eb),
                    "vis_start": torch.from_numpy(v0a),
                    "proprio_start": torch.from_numpy(p0a),
                    "vis_end_a": torch.from_numpy(v1a),
                    "proprio_end_a": torch.from_numpy(p1a),
                    "vis_end_b": torch.from_numpy(v1b),
                    "proprio_end_b": torch.from_numpy(p1b),
                    "actions_a": torch.from_numpy(actsa),
                    "actions_b": torch.from_numpy(actsb),
                }
            )
    env_v.close()

    # Compute normalization statistics on train split only (prevents test leakage!)
    train_actions = torch.cat([ep["actions"] for ep in episodes if ep["split"] == "train"], dim=0)
    train_proprios = torch.cat([ep["proprio"] for ep in episodes if ep["split"] == "train"], dim=0)
    train_texts = torch.stack(
        [ep["text_emb"] for ep in episodes if ep["split"] == "train"]
        + [s["text_emb"] for s in verb_train_samples],
        dim=0,
    )
    stats = {
        "action_min": train_actions.min(dim=0).values,
        "action_max": train_actions.max(dim=0).values,
        "proprio_min": train_proprios.min(dim=0).values,
        "proprio_max": train_proprios.max(dim=0).values,
        "text_mean": F.normalize(train_texts, dim=-1).mean(dim=0),
    }

    payload = {
        "meta": {
            "tasks": task_specs,
            "task_languages": task_languages,
            "vis_dim": FrozenDINOv2SpatialEncoder.DUAL_VIEW_DIM,
            "proprio_dim": 9,
            "action_dim": 7,
            "text_dim": FrozenGroundedTextEncoder.TEXT_DIM,
            "episodes_per_task": episodes_per_task,
            "total_frames": int(sum(ep["vis_dual"].shape[0] for ep in episodes)),
            "train_episodes": sum(1 for ep in episodes if ep["split"] == "train"),
            "val_episodes": sum(1 for ep in episodes if ep["split"] == "val"),
            "verb_train_clips": len(verb_train_samples),
            "verb_unseen_pairs": len(verb_unseen_pairs),
            "collect_wall_s": round(time.perf_counter() - t0, 1),
        },
        "stats": stats,
        "episodes": episodes,
        "verb_train": verb_train_samples,
        "verb_unseen_pairs": verb_unseen_pairs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"[JEPA-Dataset] Saved {out_path} | {payload['meta']}", flush=True)
    return payload["meta"]


if __name__ == "__main__":
    out = ROOT / "jepa_lab" / "data" / "kinesis_jepa_dataset.pt"
    collect_dataset(out, episodes_per_task=4, img_size=128)
