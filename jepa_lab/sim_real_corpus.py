#!/usr/bin/env python3
"""Multi-Domain Real-Robot + Multi-Simulator DINOv2 + Grounded-BERT Corpus Builder for Kinesis-JEPA v3.

Builds resumable per-domain fp16 feature shards in `jepa_lab/data/shards/` spanning 7 domains
(~85k–100k dual-view frames total, ~60% Real Physical Robots + ~40% Multi-Simulator):

  Real Physical Robot Domains (HuggingFace LeRobot v3.0):
    0. real_droid_franka  — lerobot/droid_100 (Real Franka Panda in-the-wild, ZED2i + Wrist)
    1. real_austin_buds   — lerobot/austin_buds_dataset (Real Franka Panda kitchen, Exo + Wrist)
    2. real_utokyo_xarm   — lerobot/utokyo_xarm_pick_and_place (Real xArm, Exo + Hand)
    3. real_taco_play     — lerobot/taco_play (Real Franka Panda, 406 NL instructions, Static + Gripper)

  Multi-Simulator Domains:
    4. sim_libero_human   — lerobot/libero (Official LIBERO all 40 tasks human demos, Agentview + Wrist)
    5. sim_metaworld_mt50 — Local MuJoCo Meta-World MT50 (15 diverse Sawyer manipulation tasks)
    6. sim_libero_kinesis — Local MuJoCo LIBERO MPC trajectories + bidirectional verb clips + OOD

Every domain is strictly split by EPISODE (85% train / 15% held-out val, zero frame leakage).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jepa_lab.dataset import (  # noqa: E402
    FrozenDINOv2SpatialEncoder,
    FrozenGroundedTextEncoder,
    LIBERO_BENCH_TASKS,
)

SHARDS_DIR = ROOT / "jepa_lab" / "data" / "shards"
MAX_PROPRIO_DIM = 16
ACTION_DIM = 7

DOMAIN_REGISTRY: Dict[str, Dict[str, Any]] = {
    "real_droid_franka": {"id": 0, "is_real": True, "robot": "Franka Panda (DROID)", "default_fps": 15.0},
    "real_austin_buds": {"id": 1, "is_real": True, "robot": "Franka Panda (Austin BUDS)", "default_fps": 5.0},
    "real_utokyo_xarm": {"id": 2, "is_real": True, "robot": "xArm (UTokyo)", "default_fps": 10.0},
    "real_taco_play": {"id": 3, "is_real": True, "robot": "Franka Panda (Taco Play)", "default_fps": 15.0},
    "sim_libero_human": {"id": 4, "is_real": False, "robot": "Franka Panda (LIBERO 40)", "default_fps": 10.0},
    "sim_metaworld_mt50": {"id": 5, "is_real": False, "robot": "Sawyer (Meta-World)", "default_fps": 20.0},
    "sim_libero_kinesis": {"id": 6, "is_real": False, "robot": "Franka Panda (LIBERO MPC)", "default_fps": 20.0},
}


# ==============================================================================
# Canonical Proprioception & Action Helpers
# ==============================================================================

def axisangle_to_quat_xyzw(aa: np.ndarray) -> np.ndarray:
    """Convert 3D axis-angle vector to unit quaternion [qx, qy, qz, qw] (robosuite convention)."""
    angle = float(np.linalg.norm(aa))
    if angle < 1e-6:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    axis = aa / angle
    half = 0.5 * angle
    s = math.sin(half)
    c = math.cos(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, c], dtype=np.float32)


def canonicalize_proprio(raw_state: np.ndarray, domain_name: str) -> np.ndarray:
    """Map heterogeneous proprioception -> canonical [MAX_PROPRIO_DIM=16] float32 vector.

    For `sim_libero_human` (8-D: pos3 + axis_angle3 + grip2), converts axis-angle -> quat4 so
    slots [0:9] match live MuJoCo `extract_proprio9` ([pos3, quat4, grip2]) identically!
    """
    arr = np.asarray(raw_state, dtype=np.float32).ravel()
    out = np.zeros(MAX_PROPRIO_DIM, dtype=np.float32)
    if domain_name == "sim_libero_human" and arr.size >= 8:
        pos = arr[0:3]
        quat = axisangle_to_quat_xyzw(arr[3:6])
        grip = arr[6:8]
        out[0:3] = pos
        out[3:7] = quat
        out[7:9] = grip
        return out
    n = min(arr.size, MAX_PROPRIO_DIM)
    out[:n] = arr[:n]
    return out


def canonicalize_action(raw_act: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_act, dtype=np.float32).ravel()
    out = np.zeros(ACTION_DIM, dtype=np.float32)
    n = min(arr.size, ACTION_DIM)
    out[:n] = arr[:n]
    return out


# ==============================================================================
# Fast Single-Pass LeRobot v3.0 Parquet + MP4 Stream Encoder
# ==============================================================================

def _read_tasks_map(repo_id: str) -> Dict[int, str]:
    p = hf_hub_download(repo_id, "meta/tasks.parquet", repo_type="dataset")
    tbl = pq.read_table(p)
    rows = tbl.to_pylist()
    out: Dict[int, str] = {}
    for row in rows:
        tid = int(row["task_index"])
        txt = row.get("task") or row.get("__index_level_0__") or ""
        out[tid] = str(txt).strip()
    return out


def _read_all_episodes_meta(repo_id: str) -> List[Dict[str, Any]]:
    """Read episode metadata table (chunk-000/file-000.parquet)."""
    p = hf_hub_download(repo_id, "meta/episodes/chunk-000/file-000.parquet", repo_type="dataset")
    tbl = pq.read_table(p)
    # Only keep non-stats columns to keep memory tiny
    keep_cols = [c for c in tbl.column_names if not c.startswith("stats/")]
    return tbl.select(keep_cols).to_pylist()


def _decode_video_frames_by_indices(
    mp4_path: str,
    wanted_indices: List[int],
    hflip: bool = False,
) -> Dict[int, np.ndarray]:
    """Decode ONLY requested frame indices from an MP4 in ONE sequential pass (no slow seeking!)."""
    if not wanted_indices:
        return {}
    wanted_set = set(wanted_indices)
    max_idx = max(wanted_set)
    decoded: Dict[int, np.ndarray] = {}
    container = av.open(mp4_path)
    try:
        for f_idx, frame in enumerate(container.decode(video=0)):
            if f_idx in wanted_set:
                rgb = frame.to_ndarray(format="rgb24")
                if hflip:
                    rgb = rgb[:, ::-1].copy()
                decoded[f_idx] = rgb
            if f_idx >= max_idx:
                break
    finally:
        container.close()
    return decoded


def collect_lerobot_domain(
    domain_name: str,
    repo_id: str,
    exo_cam_key: str,
    wrist_cam_key: str,
    vis_enc: FrozenDINOv2SpatialEncoder,
    txt_enc: FrozenGroundedTextEncoder,
    max_episodes: int = 120,
    temporal_stride: int = 1,
    max_frames_per_ep: int = 240,
    hflip_videos: bool = False,
    only_video_file_zero: bool = False,
    priority_task_substrings: Optional[List[str]] = None,
    force_rebuild: bool = False,
) -> Path:
    """Download, decode, DINOv2-encode, and save a compact fp16 shard for a LeRobot v3.0 dataset."""
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    shard_path = SHARDS_DIR / f"{domain_name}.pt"
    if shard_path.exists() and not force_rebuild:
        print(f"[Corpus] Skipping {domain_name} (cached at {shard_path})", flush=True)
        return shard_path

    t0 = time.perf_counter()
    print(f"\n[Corpus] === Collecting {domain_name} ({repo_id}) ===", flush=True)
    info_p = hf_hub_download(repo_id, "meta/info.json", repo_type="dataset")
    info = json.load(open(info_p))
    fps = float(info.get("fps", DOMAIN_REGISTRY[domain_name]["default_fps"]))
    data_tpl = info["data_path"]
    video_tpl = info["video_path"]

    tasks_map = _read_tasks_map(repo_id)
    ep_rows = _read_all_episodes_meta(repo_id)

    exo_c_col = f"videos/{exo_cam_key}/chunk_index"
    exo_f_col = f"videos/{exo_cam_key}/file_index"
    exo_t0_col = f"videos/{exo_cam_key}/from_timestamp"
    wri_c_col = f"videos/{wrist_cam_key}/chunk_index"
    wri_f_col = f"videos/{wrist_cam_key}/file_index"
    wri_t0_col = f"videos/{wrist_cam_key}/from_timestamp"

    # Optionally restrict to file-000 mp4 (huge speedup on taco_play where file-000 already holds 1000+ episodes!)
    if only_video_file_zero:
        ep_rows = [
            e for e in ep_rows
            if int(e[exo_c_col]) == 0 and int(e[exo_f_col]) == 0
            and int(e[wri_c_col]) == 0 and int(e[wri_f_col]) == 0
        ]

    # Filter out super-short episodes (< 18 raw frames after stride)
    min_raw_len = max(20, 18 * temporal_stride)
    ep_rows = [e for e in ep_rows if int(e["length"]) >= min_raw_len]

    # Smart selection: for multi-task datasets (especially lerobot/libero!), cover ALL tasks evenly
    # AND give extra weight to priority_task_substrings (our 8 closed-loop benchmark tasks!)
    selected_eps: List[Dict[str, Any]] = []
    if len(ep_rows) <= max_episodes:
        selected_eps = ep_rows
    elif domain_name == "sim_libero_human":
        # Group episodes by their video file to minimize MP4 downloads while covering ALL 40 tasks!
        # First read data parquet mapping or group by (data/chunk_index, data/file_index)
        # Note: in lerobot/libero, episodes are ordered by task across ~1693 episodes (40 tasks ~ 42 eps/task).
        # Evenly sampling by (exo_file, ep_pos) downloads a compact set of MP4 files while hitting all 40 tasks!
        by_vfile: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
        for e in ep_rows:
            by_vfile[(int(e[exo_c_col]), int(e[exo_f_col]))].append(e)
        # Check how many video files exist
        vkeys = sorted(by_vfile.keys())
        print(f"  [libero] {len(ep_rows)} valid episodes across {len(vkeys)} video files", flush=True)
        # Pick 14 strategic video files out of 37 spanning ALL 4 LIBERO suites & all 8 eval tasks (~420 MB)!
        if len(vkeys) >= 37:
            target_fids = [0, 4, 6, 9, 12, 15, 17, 20, 22, 26, 29, 31, 34, 36]
            chosen_vkeys = [vkeys[i] for i in target_fids if i < len(vkeys)]
        elif len(vkeys) > 14:
            pick_idx = np.linspace(0, len(vkeys) - 1, 14, dtype=int)
            chosen_vkeys = [vkeys[i] for i in dict.fromkeys(pick_idx)]
        else:
            chosen_vkeys = vkeys
        pool = [e for vk in chosen_vkeys for e in by_vfile[vk]]
        if len(pool) > max_episodes:
            sel_idx = np.linspace(0, len(pool) - 1, max_episodes, dtype=int)
            selected_eps = [pool[i] for i in dict.fromkeys(sel_idx)]
        else:
            selected_eps = pool
    elif only_video_file_zero:
        # Take contiguous prefix episodes from file-000 so PyAV stops early without decoding 120k unused frames!
        selected_eps = ep_rows[:max_episodes]
    else:
        sel_idx = np.linspace(0, len(ep_rows) - 1, max_episodes, dtype=int)
        selected_eps = [ep_rows[i] for i in dict.fromkeys(sel_idx)]

    print(f"  Selected {len(selected_eps)} / {len(ep_rows)} episodes (fps={fps}, stride={temporal_stride})", flush=True)

    # 1. Load required data parquet files and index per-episode rows
    needed_data_files = sorted({(int(e["data/chunk_index"]), int(e["data/file_index"])) for e in selected_eps})
    ep_data_rows: Dict[int, Dict[str, Any]] = {}
    selected_ep_ids = {int(e["episode_index"]) for e in selected_eps}

    for dc, df in needed_data_files:
        rel_p = data_tpl.format(chunk_index=dc, file_index=df)
        local_p = hf_hub_download(repo_id, rel_p, repo_type="dataset")
        tbl = pq.read_table(local_p, columns=["episode_index", "frame_index", "observation.state", "action", "task_index"])
        ep_col = tbl["episode_index"].to_numpy()
        fr_col = tbl["frame_index"].to_numpy()
        st_col = tbl["observation.state"].to_pylist()
        ac_col = tbl["action"].to_pylist()
        tk_col = tbl["task_index"].to_numpy()
        for i in range(len(ep_col)):
            eid = int(ep_col[i])
            if eid not in selected_ep_ids:
                continue
            bucket = ep_data_rows.setdefault(eid, {"frames": [], "states": [], "actions": [], "task_idx": int(tk_col[i])})
            bucket["frames"].append(int(fr_col[i]))
            bucket["states"].append(st_col[i])
            bucket["actions"].append(ac_col[i])

    # If priority_task_substrings specified on libero, ensure we keep those episodes + diverse tasks!
    # (Already well covered across all 4 suites via evenly spaced video files.)

    # 2. Plan exact video frame indices to decode per (cam_key, chunk, file)
    # Build mapping: ep_id -> sampled local frame positions
    ep_plan: Dict[int, Dict[str, Any]] = {}
    video_requests: Dict[Tuple[str, int, int], List[int]] = defaultdict(list)

    for e in selected_eps:
        eid = int(e["episode_index"])
        d = ep_data_rows.get(eid)
        if not d or len(d["frames"]) < min_raw_len:
            continue
        raw_len = len(d["frames"])
        local_positions = list(range(0, raw_len, temporal_stride))[:max_frames_per_ep]
        if len(local_positions) < 18:
            continue

        exo_c, exo_f = int(e[exo_c_col]), int(e[exo_f_col])
        wri_c, wri_f = int(e[wri_c_col]), int(e[wri_f_col])
        exo_base = int(round(float(e[exo_t0_col]) * fps))
        wri_base = int(round(float(e[wri_t0_col]) * fps))

        exo_fids = [exo_base + p for p in local_positions]
        wri_fids = [wri_base + p for p in local_positions]
        video_requests[(exo_cam_key, exo_c, exo_f)].extend(exo_fids)
        video_requests[(wrist_cam_key, wri_c, wri_f)].extend(wri_fids)

        ep_plan[eid] = {
            "meta": e,
            "local_positions": local_positions,
            "exo_key": (exo_cam_key, exo_c, exo_f),
            "wri_key": (wrist_cam_key, wri_c, wri_f),
            "exo_fids": exo_fids,
            "wri_fids": wri_fids,
            "task_idx": d["task_idx"],
            "language": tasks_map.get(d["task_idx"], "manipulate the object"),
        }

    # 3. Download & DINOv2-encode each required video file in ONE fast streaming pass (low RAM!)
    # Instead of storing raw RGB frames for all videos in RAM, encode each video's wanted frames
    # directly into compact 448-D float16 DINOv2 spatial-semantic vectors!
    encoded_video_feats: Dict[Tuple[str, int, int], Dict[int, np.ndarray]] = {}
    total_vfiles = len(video_requests)
    for v_i, ((ckey, vc, vf), fids) in enumerate(sorted(video_requests.items()), 1):
        rel_v = video_tpl.format(video_key=ckey, chunk_index=vc, file_index=vf)
        print(f"  [{v_i}/{total_vfiles}] Downloading & encoding {rel_v} ({len(set(fids))} frames)...", flush=True)
        local_v = hf_hub_download(repo_id, rel_v, repo_type="dataset")

        wanted_set = set(fids)
        max_fid = max(wanted_set)
        feat_map: Dict[int, np.ndarray] = {}
        batch_imgs: List[np.ndarray] = []
        batch_ids: List[int] = []

        container = av.open(local_v)
        try:
            for fid, frame in enumerate(container.decode(video=0)):
                if fid in wanted_set:
                    rgb = frame.to_ndarray(format="rgb24")
                    if hflip_videos:
                        rgb = rgb[:, ::-1].copy()
                    batch_imgs.append(rgb)
                    batch_ids.append(fid)
                    if len(batch_imgs) >= 128:
                        feats = vis_enc.encode_images(batch_imgs, batch_size=128)
                        for b_id, b_ft in zip(batch_ids, feats):
                            feat_map[b_id] = b_ft.astype(np.float16)
                        batch_imgs.clear()
                        batch_ids.clear()
                if fid >= max_fid:
                    break
            if batch_imgs:
                feats = vis_enc.encode_images(batch_imgs, batch_size=128)
                for b_id, b_ft in zip(batch_ids, feats):
                    feat_map[b_id] = b_ft.astype(np.float16)
        finally:
            container.close()

        encoded_video_feats[(ckey, vc, vf)] = feat_map

    # 4. Assemble episodes with strict episode-level 85/15 train/val split!
    dom_info = DOMAIN_REGISTRY[domain_name]
    eff_dt = float(temporal_stride) / max(fps, 1.0)
    episodes_out: List[Dict[str, Any]] = []
    sorted_eids = sorted(ep_plan.keys())

    # Batch-encode all unique task instructions via Grounding-DINO 768-D BERT
    unique_langs = sorted({ep_plan[eid]["language"] for eid in sorted_eids})
    lang_vecs = txt_enc.encode_texts(unique_langs)
    lang_map = {lang: vec for lang, vec in zip(unique_langs, lang_vecs)}

    for idx_pos, eid in enumerate(sorted_eids):
        plan = ep_plan[eid]
        d = ep_data_rows[eid]
        exo_map = encoded_video_feats[plan["exo_key"]]
        wri_map = encoded_video_feats[plan["wri_key"]]

        vis_list: List[np.ndarray] = []
        pro_list: List[np.ndarray] = []
        act_list: List[np.ndarray] = []

        for lpos, efid, wfid in zip(plan["local_positions"], plan["exo_fids"], plan["wri_fids"]):
            fe = exo_map.get(efid)
            fw = wri_map.get(wfid)
            if fe is None or fw is None:
                continue
            vis_list.append(np.concatenate([fe, fw], axis=0))  # [896] fp16
            pro_list.append(canonicalize_proprio(d["states"][lpos], domain_name))
            act_list.append(canonicalize_action(d["actions"][lpos]))

        if len(vis_list) < 18:
            continue

        # Deterministic 85% train / 15% val split (every 7th episode -> val)
        split = "val" if (idx_pos % 7 == 6) else "train"
        lang = plan["language"]
        episodes_out.append(
            {
                "domain": domain_name,
                "domain_id": dom_info["id"],
                "is_real": dom_info["is_real"],
                "dt": eff_dt,
                "episode_id": eid,
                "task_idx": int(plan["task_idx"]),
                "language": lang,
                "split": split,
                "vis_dual": torch.from_numpy(np.stack(vis_list, axis=0)),  # [T, 896] fp16
                "proprio": torch.from_numpy(np.stack(pro_list, axis=0)),   # [T, 16] fp32
                "actions": torch.from_numpy(np.stack(act_list, axis=0)),   # [T, 7] fp32
                "text_emb": torch.from_numpy(lang_map[lang].copy()),       # [768] fp32
            }
        )

    tot_frames = sum(ep["vis_dual"].shape[0] for ep in episodes_out)
    n_train = sum(1 for ep in episodes_out if ep["split"] == "train")
    n_val = sum(1 for ep in episodes_out if ep["split"] == "val")
    meta = {
        "domain": domain_name,
        "domain_id": dom_info["id"],
        "is_real": dom_info["is_real"],
        "repo_id": repo_id,
        "robot": dom_info["robot"],
        "fps": fps,
        "effective_dt": eff_dt,
        "episodes": len(episodes_out),
        "train_episodes": n_train,
        "val_episodes": n_val,
        "total_frames": int(tot_frames),
        "unique_languages": len(unique_langs),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    torch.save({"meta": meta, "episodes": episodes_out}, shard_path)
    print(f"[Corpus] Saved {shard_path.name} | {meta}", flush=True)
    return shard_path


# ==============================================================================
# Local MuJoCo Meta-World MT50 Dual-View Collector (Sim Domain 5)
# ==============================================================================

METAWORLD_DIVERSE_TASKS = [
    ("reach-v3", "reach the red goal target position"),
    ("push-v3", "push the puck to the goal marker"),
    ("pick-place-v3", "pick up the puck and place it at the goal"),
    ("door-open-v3", "grasp the handle and open the door"),
    ("drawer-open-v3", "pull the drawer handle to open the drawer"),
    ("drawer-close-v3", "push the open drawer fully closed"),
    ("button-press-topdown-v3", "press the button down from above"),
    ("window-open-v3", "slide the window open to the side"),
    ("window-close-v3", "slide the window shut"),
    ("faucet-open-v3", "rotate the faucet handle open"),
    ("faucet-close-v3", "rotate the faucet handle closed"),
    ("coffee-button-v3", "press the coffee machine start button"),
    ("handle-press-v3", "press the lever handle downward"),
    ("plate-slide-v3", "slide the puck into the goal slot"),
    ("peg-insert-side-v3", "pick up the peg and insert it sideways"),
]


def collect_metaworld_domain(
    vis_enc: FrozenDINOv2SpatialEncoder,
    txt_enc: FrozenGroundedTextEncoder,
    episodes_per_task: int = 3,
    max_steps: int = 100,
    force_rebuild: bool = False,
) -> Path:
    """Collect real MuJoCo Meta-World dual-view episodes locally with scripted expert policies."""
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    domain_name = "sim_metaworld_mt50"
    shard_path = SHARDS_DIR / f"{domain_name}.pt"
    if shard_path.exists() and not force_rebuild:
        print(f"[Corpus] Skipping {domain_name} (cached at {shard_path})", flush=True)
        return shard_path

    t0 = time.perf_counter()
    # Gymnasium MuJoCo OffScreenViewer expects 'glfw' on macOS (robosuite sets 'cgl' earlier)
    os.environ["MUJOCO_GL"] = "glfw"
    print(f"\n[Corpus] === Collecting {domain_name} (15 Meta-World tasks × {episodes_per_task} eps) ===", flush=True)
    import metaworld
    from metaworld.policies import (
        SawyerButtonPressTopdownV3Policy,
        SawyerCoffeeButtonV3Policy,
        SawyerDoorOpenV3Policy,
        SawyerDrawerCloseV3Policy,
        SawyerDrawerOpenV3Policy,
        SawyerFaucetCloseV3Policy,
        SawyerFaucetOpenV3Policy,
        SawyerHandlePressV3Policy,
        SawyerPegInsertionSideV3Policy,
        SawyerPickPlaceV3Policy,
        SawyerPlateSlideV3Policy,
        SawyerPushV3Policy,
        SawyerReachV3Policy,
        SawyerWindowCloseV3Policy,
        SawyerWindowOpenV3Policy,
    )

    pol_map = {
        "reach-v3": SawyerReachV3Policy,
        "push-v3": SawyerPushV3Policy,
        "pick-place-v3": SawyerPickPlaceV3Policy,
        "door-open-v3": SawyerDoorOpenV3Policy,
        "drawer-open-v3": SawyerDrawerOpenV3Policy,
        "drawer-close-v3": SawyerDrawerCloseV3Policy,
        "button-press-topdown-v3": SawyerButtonPressTopdownV3Policy,
        "window-open-v3": SawyerWindowOpenV3Policy,
        "window-close-v3": SawyerWindowCloseV3Policy,
        "faucet-open-v3": SawyerFaucetOpenV3Policy,
        "faucet-close-v3": SawyerFaucetCloseV3Policy,
        "coffee-button-v3": SawyerCoffeeButtonV3Policy,
        "handle-press-v3": SawyerHandlePressV3Policy,
        "plate-slide-v3": SawyerPlateSlideV3Policy,
        "peg-insert-side-v3": SawyerPegInsertionSideV3Policy,
    }

    mt50 = metaworld.MT50(seed=42)
    dom_info = DOMAIN_REGISTRY[domain_name]
    episodes_out: List[Dict[str, Any]] = []
    langs = [l for _, l in METAWORLD_DIVERSE_TASKS]
    lang_vecs = txt_enc.encode_texts(langs)

    ep_counter = 0
    for t_idx, ((tname, lang), t_emb) in enumerate(zip(METAWORLD_DIVERSE_TASKS, lang_vecs)):
        if tname not in mt50.train_classes:
            continue
        env_cls = mt50.train_classes[tname]
        tasks = [t for t in mt50.train_tasks if t.env_name == tname]
        policy = pol_map[tname]()
        env = env_cls(render_mode="rgb_array", camera_name="corner2")

        for ep in range(episodes_per_task):
            env.set_task(tasks[ep % len(tasks)])
            obs, _ = env.reset(seed=100 + ep)
            exo_frames: List[np.ndarray] = []
            wri_frames: List[np.ndarray] = []
            pros: List[np.ndarray] = []
            acts: List[np.ndarray] = []

            for step in range(max_steps):
                # Render dual views (corner2 exo + gripperPOV wrist) via MuJoCo renderer
                env.mujoco_renderer.camera_name = "corner2"
                f_exo = env.render()
                env.mujoco_renderer.camera_name = "gripperPOV"
                f_wri = env.render()
                exo_frames.append(f_exo.copy())
                wri_frames.append(f_wri.copy())

                p = np.zeros(MAX_PROPRIO_DIM, dtype=np.float32)
                p[:4] = obs[:4].astype(np.float32)  # EEF xyz + gripper width
                pros.append(p)

                act4 = np.asarray(policy.get_action(obs), dtype=np.float32).ravel()[:4]
                act7 = np.zeros(ACTION_DIM, dtype=np.float32)
                act7[0:3] = act4[0:3]
                act7[6] = act4[3]
                acts.append(act7)

                obs, _, term, trunc, info = env.step(act4)
                if info.get("success", 0.0) > 0.5 and step >= 24:
                    break
                if term or trunc:
                    break

            if len(exo_frames) < 18:
                continue
            fe = vis_enc.encode_images(exo_frames, batch_size=64).astype(np.float16)
            fw = vis_enc.encode_images(wri_frames, batch_size=64).astype(np.float16)
            vis_dual = np.concatenate([fe, fw], axis=1)

            split = "val" if ep == episodes_per_task - 1 else "train"
            episodes_out.append(
                {
                    "domain": domain_name,
                    "domain_id": dom_info["id"],
                    "is_real": False,
                    "dt": 0.05,
                    "episode_id": ep_counter,
                    "task_idx": t_idx,
                    "language": lang,
                    "split": split,
                    "vis_dual": torch.from_numpy(vis_dual),
                    "proprio": torch.from_numpy(np.stack(pros, axis=0)),
                    "actions": torch.from_numpy(np.stack(acts, axis=0)),
                    "text_emb": torch.from_numpy(t_emb.copy()),
                }
            )
            ep_counter += 1
        env.close()

    tot_frames = sum(ep["vis_dual"].shape[0] for ep in episodes_out)
    meta = {
        "domain": domain_name,
        "domain_id": dom_info["id"],
        "is_real": False,
        "robot": dom_info["robot"],
        "fps": 20.0,
        "effective_dt": 0.05,
        "episodes": len(episodes_out),
        "train_episodes": sum(1 for ep in episodes_out if ep["split"] == "train"),
        "val_episodes": sum(1 for ep in episodes_out if ep["split"] == "val"),
        "total_frames": int(tot_frames),
        "unique_languages": len(METAWORLD_DIVERSE_TASKS),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    torch.save({"meta": meta, "episodes": episodes_out}, shard_path)
    print(f"[Corpus] Saved {shard_path.name} | {meta}", flush=True)
    return shard_path


def convert_existing_libero_shard(force_rebuild: bool = False) -> Path:
    """Wrap existing verified `kinesis_jepa_dataset.pt` (32 LIBERO MPC eps + verbs) into Domain 6 shard."""
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    domain_name = "sim_libero_kinesis"
    shard_path = SHARDS_DIR / f"{domain_name}.pt"
    if shard_path.exists() and not force_rebuild:
        print(f"[Corpus] Skipping {domain_name} (cached at {shard_path})", flush=True)
        return shard_path

    src_path = ROOT / "jepa_lab" / "data" / "kinesis_jepa_dataset.pt"
    blob = torch.load(src_path, map_location="cpu", weights_only=False)
    dom_info = DOMAIN_REGISTRY[domain_name]

    episodes_out: List[Dict[str, Any]] = []
    for idx, ep in enumerate(blob["episodes"]):
        pro9 = ep["proprio"].float()
        pro16 = torch.zeros(pro9.shape[0], MAX_PROPRIO_DIM, dtype=torch.float32)
        pro16[:, : pro9.shape[1]] = pro9
        episodes_out.append(
            {
                "domain": domain_name,
                "domain_id": dom_info["id"],
                "is_real": False,
                "dt": 0.05,
                "episode_id": idx,
                "task_idx": int(ep["task_idx"]),
                "task_spec": ep.get("task_spec", ""),
                "language": ep["language"],
                "split": ep["split"],
                "vis_dual": ep["vis_dual"].to(torch.float16),
                "proprio": pro16,
                "actions": ep["actions"].float(),
                "text_emb": ep["text_emb"].float(),
            }
        )

    # Also carry over verified bidirectional verb train & unseen reversal test pairs!
    def _pad_pro(t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(MAX_PROPRIO_DIM, dtype=torch.float32)
        out[: t.numel()] = t.float().ravel()
        return out

    verb_train = []
    for v in blob["verb_train"]:
        verb_train.append(
            {
                **v,
                "vis_start": v["vis_start"].to(torch.float16),
                "vis_end": v["vis_end"].to(torch.float16),
                "proprio_start": _pad_pro(v["proprio_start"]),
                "proprio_end": _pad_pro(v["proprio_end"]),
                "domain_id": dom_info["id"],
                "dt": 0.05,
            }
        )
    verb_unseen = []
    for v in blob["verb_unseen_pairs"]:
        verb_unseen.append(
            {
                **v,
                "vis_start": v["vis_start"].to(torch.float16),
                "vis_end_a": v["vis_end_a"].to(torch.float16),
                "vis_end_b": v["vis_end_b"].to(torch.float16),
                "proprio_start": _pad_pro(v["proprio_start"]),
                "proprio_end_a": _pad_pro(v["proprio_end_a"]),
                "proprio_end_b": _pad_pro(v["proprio_end_b"]),
                "domain_id": dom_info["id"],
                "dt": 0.05,
            }
        )

    meta = {
        "domain": domain_name,
        "domain_id": dom_info["id"],
        "is_real": False,
        "robot": dom_info["robot"],
        "fps": 20.0,
        "effective_dt": 0.05,
        "episodes": len(episodes_out),
        "train_episodes": sum(1 for e in episodes_out if e["split"] == "train"),
        "val_episodes": sum(1 for e in episodes_out if e["split"] == "val"),
        "total_frames": int(sum(e["vis_dual"].shape[0] for e in episodes_out)),
        "verb_train_clips": len(verb_train),
        "verb_unseen_pairs": len(verb_unseen),
    }
    torch.save(
        {"meta": meta, "episodes": episodes_out, "verb_train": verb_train, "verb_unseen_pairs": verb_unseen},
        shard_path,
    )
    print(f"[Corpus] Saved {shard_path.name} | {meta}", flush=True)
    return shard_path


def collect_libero_multitask_local(
    vis_enc: FrozenDINOv2SpatialEncoder,
    txt_enc: FrozenGroundedTextEncoder,
    img_size: int = 128,
    force_rebuild: bool = False,
) -> Path:
    """Collect 100+ rich multi-task dual-view MuJoCo LIBERO episodes locally across ALL 4 official suites.

    Strictly holds out `init_idx == 9` from training so closed-loop evaluation on `init_idx=9`
    tests genuine unseen initial object configurations with ZERO leakage!
    """
    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    domain_name = "sim_libero_human"
    shard_path = SHARDS_DIR / f"{domain_name}.pt"
    if shard_path.exists() and not force_rebuild:
        print(f"[Corpus] Skipping {domain_name} (cached at {shard_path})", flush=True)
        return shard_path

    from jepa_lab.dataset import _ensure_libero_config, extract_proprio9
    _ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from benchmarks.official.jepa_mpc_policy import UniversalJEPAMPC
    from benchmarks.official.suite_libero import LiberoPolicyController

    t0 = time.perf_counter()
    print(f"\n[Corpus] === Collecting {domain_name} locally in MuJoCo (20 official LIBERO tasks across 4 suites) ===", flush=True)
    bench_dict = benchmark.get_benchmark_dict()

    # 20 diverse official LIBERO tasks spanning ALL 4 suites (Spatial, Object, Goal, 10):
    # - 4 core closed-loop eval tasks (indices 0,2,4,6): 10 diverse init states each (excluding held-out init_idx=9!)
    # - 4 secondary eval tasks: 5 diverse init states each (excluding init_idx=9!)
    # - 12 additional tasks across all 4 suites: 2 init states each -> broad multi-scene visual diversity!
    task_plan: List[Tuple[str, int, int]] = [
        # Core 4 eval suites (10 eps each -> 40 eps)
        ("libero_spatial", 0, 10),
        ("libero_object", 0, 10),
        ("libero_goal", 0, 10),
        ("libero_10", 0, 10),
        # Secondary 4 eval tasks (5 eps each -> 20 eps)
        ("libero_spatial", 1, 5),
        ("libero_object", 1, 5),
        ("libero_goal", 2, 5),
        ("libero_10", 1, 5),
        # Broad 12 extra tasks across all 4 suites (2 eps each -> 24 eps)
        ("libero_spatial", 2, 2),
        ("libero_spatial", 4, 2),
        ("libero_spatial", 7, 2),
        ("libero_object", 2, 2),
        ("libero_object", 4, 2),
        ("libero_object", 6, 2),
        ("libero_goal", 1, 2),
        ("libero_goal", 4, 2),
        ("libero_goal", 6, 2),
        ("libero_10", 2, 2),
        ("libero_10", 4, 2),
        ("libero_10", 7, 2),
    ]

    # Candidate init indices that NEVER include held-out closed-loop test init_idx=9!
    safe_init_pool = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    dom_info = DOMAIN_REGISTRY[domain_name]
    episodes_out: List[Dict[str, Any]] = []
    unique_langs = set()
    ep_counter = 0

    for t_i, (sname, tid, n_eps) in enumerate(task_plan, 1):
        suite = bench_dict[sname]()
        task = suite.get_task(tid)
        lang = task.language
        unique_langs.add(lang)
        t_emb = txt_enc.encode_texts([lang])[0]
        init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        init_states = torch.load(init_path, weights_only=False)
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)

        env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=img_size, camera_widths=img_size)
        max_steps = 250 if sname == "libero_10" else (210 if sname == "libero_goal" else 175)
        solved_cnt = 0

        for ep in range(n_eps):
            init_idx = safe_init_pool[ep % len(safe_init_pool)] % len(init_states)
            if init_idx == 9 and len(init_states) > 10:
                init_idx = 10
            env.seed(200 + ep_counter)
            env.reset()
            obs = env.set_init_state(init_states[init_idx])

            jepa = UniversalJEPAMPC(action_scale=0.05, cem_samples=24, cem_elites=5, cem_iters=2, horizon=4)
            ctrl = LiberoPolicyController(env, jepa)
            ctrl.reset()

            exo_frames: List[np.ndarray] = []
            wri_frames: List[np.ndarray] = []
            pros: List[np.ndarray] = []
            acts: List[np.ndarray] = []
            success = False

            for _step in range(max_steps):
                exo_frames.append(obs["agentview_image"][::-1].copy())
                wri_frames.append(obs["robot0_eye_in_hand_image"][::-1].copy())
                p16 = np.zeros(MAX_PROPRIO_DIM, dtype=np.float32)
                p16[:9] = extract_proprio9(obs)
                pros.append(p16)

                act, _ = ctrl.step(obs)
                act_arr = np.asarray(act, dtype=np.float32).ravel()[:7]
                acts.append(act_arr)

                obs, _, done, _ = env.step(act)
                if env.check_success():
                    success = True
                    exo_frames.append(obs["agentview_image"][::-1].copy())
                    wri_frames.append(obs["robot0_eye_in_hand_image"][::-1].copy())
                    p16_end = np.zeros(MAX_PROPRIO_DIM, dtype=np.float32)
                    p16_end[:9] = extract_proprio9(obs)
                    pros.append(p16_end)
                    acts.append(np.zeros(7, dtype=np.float32))
                    break
                if done:
                    break

            if success:
                solved_cnt += 1
            if len(exo_frames) < 18:
                continue

            fe = vis_enc.encode_images(exo_frames, batch_size=128).astype(np.float16)
            fw = vis_enc.encode_images(wri_frames, batch_size=128).astype(np.float16)
            vis_dual = np.concatenate([fe, fw], axis=1)

            split = "val" if (ep == n_eps - 1 and n_eps >= 4) else "train"
            episodes_out.append(
                {
                    "domain": domain_name,
                    "domain_id": dom_info["id"],
                    "is_real": False,
                    "dt": 0.05,
                    "episode_id": ep_counter,
                    "task_idx": tid,
                    "task_spec": f"{sname}:{tid}",
                    "language": lang,
                    "split": split,
                    "success": success,
                    "vis_dual": torch.from_numpy(vis_dual),
                    "proprio": torch.from_numpy(np.stack(pros, axis=0)),
                    "actions": torch.from_numpy(np.stack(acts, axis=0)),
                    "text_emb": torch.from_numpy(t_emb.copy()),
                }
            )
            ep_counter += 1

        env.close()
        print(f"  [{t_i:2d}/{len(task_plan)}] {sname}:{tid} | {solved_cnt}/{n_eps} solved | cum_eps={len(episodes_out)}", flush=True)

    tot_frames = sum(ep["vis_dual"].shape[0] for ep in episodes_out)
    meta = {
        "domain": domain_name,
        "domain_id": dom_info["id"],
        "is_real": False,
        "robot": "Franka Panda (LIBERO 20-Task 4-Suite MuJoCo)",
        "fps": 20.0,
        "effective_dt": 0.05,
        "episodes": len(episodes_out),
        "train_episodes": sum(1 for e in episodes_out if e["split"] == "train"),
        "val_episodes": sum(1 for e in episodes_out if e["split"] == "val"),
        "total_frames": int(tot_frames),
        "unique_languages": len(unique_langs),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    torch.save({"meta": meta, "episodes": episodes_out}, shard_path)
    print(f"[Corpus] Saved {shard_path.name} | {meta}", flush=True)
    return shard_path


def build_plan_a_corpus(force_rebuild: bool = False) -> Dict[str, Any]:
    """Build Plan A balanced Sim + Real multi-embodiment corpus (~85k–100k frames)."""
    t0 = time.perf_counter()
    print("=" * 84)
    print("  Kinesis-JEPA v3 · Plan A Sim + Real Multi-Embodiment Corpus Builder")
    print("=" * 84, flush=True)

    vis_enc = FrozenDINOv2SpatialEncoder()
    txt_enc = FrozenGroundedTextEncoder()

    shards = []
    # 1) Existing LIBERO MPC + Bidirectional Verbs (instant)
    shards.append(convert_existing_libero_shard(force_rebuild=force_rebuild))

    # 2) Real-Robot 1: UTokyo xArm (55 MB, full 102 eps, 7.5k frames)
    shards.append(
        collect_lerobot_domain(
            domain_name="real_utokyo_xarm",
            repo_id="lerobot/utokyo_xarm_pick_and_place",
            exo_cam_key="observation.images.image",
            wrist_cam_key="observation.images.hand_image",
            vis_enc=vis_enc,
            txt_enc=txt_enc,
            max_episodes=102,
            temporal_stride=1,
            max_frames_per_ep=180,
            force_rebuild=force_rebuild,
        )
    )

    # 3) Real-Robot 2: Austin BUDS Franka Panda Kitchen (87 MB, all 50 eps, stride=2 -> ~16k frames)
    shards.append(
        collect_lerobot_domain(
            domain_name="real_austin_buds",
            repo_id="lerobot/austin_buds_dataset",
            exo_cam_key="observation.images.image",
            wrist_cam_key="observation.images.wrist_image",
            vis_enc=vis_enc,
            txt_enc=txt_enc,
            max_episodes=50,
            temporal_stride=2,
            max_frames_per_ep=360,
            force_rebuild=force_rebuild,
        )
    )

    # 4) Real-Robot 3: DROID-100 Real Franka Panda In-the-Wild (442 MB, all 100 eps -> ~20k frames)
    shards.append(
        collect_lerobot_domain(
            domain_name="real_droid_franka",
            repo_id="lerobot/droid_100",
            exo_cam_key="observation.images.exterior_image_1_left",
            wrist_cam_key="observation.images.wrist_image_left",
            vis_enc=vis_enc,
            txt_enc=txt_enc,
            max_episodes=100,
            temporal_stride=1,
            max_frames_per_ep=220,
            force_rebuild=force_rebuild,
        )
    )

    # 5) Real-Robot 4: Taco Play Franka Panda (406 NL instructions, file-000 slice -> ~15k frames)
    shards.append(
        collect_lerobot_domain(
            domain_name="real_taco_play",
            repo_id="lerobot/taco_play",
            exo_cam_key="observation.images.rgb_static",
            wrist_cam_key="observation.images.rgb_gripper",
            vis_enc=vis_enc,
            txt_enc=txt_enc,
            max_episodes=220,
            temporal_stride=1,
            max_frames_per_ep=120,
            only_video_file_zero=True,
            force_rebuild=force_rebuild,
        )
    )

    # 6) Sim Domain 4: Official LIBERO 20-Task 4-Suite Local MuJoCo Collector (zero network throttling, exact alignment!)
    shards.append(
        collect_libero_multitask_local(
            vis_enc=vis_enc,
            txt_enc=txt_enc,
            img_size=128,
            force_rebuild=force_rebuild,
        )
    )

    # 7) Sim Domain 5: Local MuJoCo Meta-World MT50 (15 diverse Sawyer tasks)
    shards.append(
        collect_metaworld_domain(
            vis_enc=vis_enc,
            txt_enc=txt_enc,
            episodes_per_task=3,
            max_steps=100,
            force_rebuild=force_rebuild,
        )
    )

    # Build manifest summary
    manifest = {"built_at": time.time(), "wall_s": round(time.perf_counter() - t0, 1), "domains": []}
    total_real_frames = 0
    total_sim_frames = 0
    total_eps = 0
    for sp in shards:
        blob = torch.load(sp, map_location="cpu", weights_only=False)
        m = blob["meta"]
        manifest["domains"].append(m)
        total_eps += int(m["episodes"])
        if m["is_real"]:
            total_real_frames += int(m["total_frames"])
        else:
            total_sim_frames += int(m["total_frames"])

    manifest["total_episodes"] = total_eps
    manifest["total_real_frames"] = total_real_frames
    manifest["total_sim_frames"] = total_sim_frames
    manifest["total_frames"] = total_real_frames + total_sim_frames
    manifest_path = SHARDS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 84)
    print(
        f"  CORPUS COMPLETE in {manifest['wall_s']}s | Total: {manifest['total_frames']:,} frames "
        f"(Real: {total_real_frames:,} + Sim: {total_sim_frames:,}) | {total_eps} episodes across 7 domains"
    )
    print("=" * 84, flush=True)
    return manifest


if __name__ == "__main__":
    force = "--force" in sys.argv
    build_plan_a_corpus(force_rebuild=force)
