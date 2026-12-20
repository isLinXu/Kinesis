#!/usr/bin/env python3
"""Domain-Randomized Visual-Invariance Trainer for Kinesis-JEPA v2 (Zero Leakage).

Builds paired `(vis_clean, vis_corrupt)` dual-view DINOv2-small features from REAL
pixel-level corruptions (exposure shift, Gaussian pixel noise, random occlusion cutouts,
single-view blackout, and mild motion-blur/contrast jitter) inside real MuJoCo LIBERO
rollouts using training init states strictly DISJOINT from Pillar 4B eval init states (3, 9).

Also merges successful real demonstrations from `sim_libero_human.pt` (train split only)
and original bidirectional verb clips from `kinesis_jepa_dataset.pt`, then trains
`KinesisJEPAv2` (exact same 5.93M architecture, strict=True checkpoint compatible!) with:
  1. Clean-Target EMA Visual-Invariance Distillation: encode(vis_corrupt) -> sg(encode_tgt(vis_clean))
  2. Roll-JEPA 4x4 factorized BPTT rollout against clean future EMA targets
  3. ZT-CTA Centered Tangent Alignment on bidirectional verb clips (zero-shot verb reversal)
  4. Dual-endpoint causal-confusion-free IntentChunkActor L1 loss from BOTH clean & corrupted views
  5. Full-rank VICReg variance-covariance anti-collapse regularizer
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBERO_REPO = ROOT / "third_party" / "LIBERO"
if LIBERO_REPO.exists() and str(LIBERO_REPO) not in sys.path:
    sys.path.insert(0, str(LIBERO_REPO))

from jepa_lab.dataset import (
    FrozenDINOv2SpatialEncoder,
    FrozenGroundedTextEncoder,
    LIBERO_BENCH_TASKS,
    _ensure_libero_config,
    extract_proprio9,
    get_device,
)
from jepa_lab.models import (
    KinesisJEPAv2,
    tangent_hybrid_loss,
)
from jepa_lab.train_and_eval import (
    HORIZON,
    build_windows,
    evaluate_offline_4dims,
    stack_verb_clips,
)


def domain_randomize_rgb(img_np: np.ndarray, rng: np.random.Generator, allow_blackout: bool = False) -> np.ndarray:
    """Generic camera-corruption augmentation (no benchmark seed peeking)."""
    if allow_blackout and rng.random() < 0.14:
        return np.zeros_like(img_np)
    out = img_np.astype(np.float32)
    # Exposure gain & brightness bias
    gain = float(rng.uniform(0.68, 1.32))
    bias = float(rng.uniform(-22.0, 22.0))
    out = out * gain + bias
    # Channel-correlated sensor noise
    sigma = float(rng.uniform(6.0, 26.0))
    out += rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    # Random dark rectangular occlusion patches (1 or 2 patches)
    h, w = out.shape[:2]
    n_patches = 1 if rng.random() < 0.80 else 2
    for _ in range(n_patches):
        if rng.random() < 0.85:
            ph = int(rng.integers(max(8, h // 8), max(12, h // 3)))
            pw = int(rng.integers(max(8, w // 8), max(12, w // 3)))
            y0 = int(rng.integers(0, max(1, h - ph)))
            x0 = int(rng.integers(0, max(1, w - pw)))
            out[y0 : y0 + ph, x0 : x0 + pw, :] = float(rng.uniform(8.0, 75.0))
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def collect_paired_corrupted_episodes(
    vis_enc: FrozenDINOv2SpatialEncoder,
    txt_enc: FrozenGroundedTextEncoder,
    img_size: int = 128,
    seed: int = 777,
) -> List[Dict[str, Any]]:
    """Collect paired clean+corrupted dual-view DINOv2 episodes on train-only init states.

    Strictly excludes Pillar 4B evaluation init indices (3 and 9)!
    """
    _ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from benchmarks.official.jepa_mpc_policy import UniversalJEPAMPC
    from benchmarks.official.suite_libero import LiberoPolicyController

    rng = np.random.default_rng(seed)
    bench_dict = benchmark.get_benchmark_dict()

    # Disjoint train init indices (never 3 or 9!)
    # Focus heavily on the 4 suites evaluated in Pillar 4B, plus sibling tasks for generalization
    train_specs = [
        (0, [0, 1, 2, 4, 5, 6, 7, 8, 10, 11]),   # libero_spatial:0
        (1, [0, 2, 6]),                           # libero_spatial:1
        (2, [0, 1, 2, 4, 5, 6, 7, 8, 10, 11]),   # libero_object:0
        (3, [0, 2, 6]),                           # libero_object:1
        (4, [0, 2, 4, 6, 8, 10]),                 # libero_goal:0
        (5, [0, 2, 6]),                           # libero_goal:2
        (6, [0, 2, 6]),                           # libero_10:0
        (7, [0, 2]),                              # libero_10:1
    ]

    paired_eps: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for task_idx, init_list in train_specs:
        sname, tid = LIBERO_BENCH_TASKS[task_idx]
        suite = bench_dict[sname]()
        task = suite.get_task(tid)
        init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        init_states = torch.load(init_path, weights_only=False)
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        text_emb = txt_enc.encode_texts([task.language])[0]

        env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=img_size, camera_widths=img_size)
        max_steps = 220 if sname == "libero_goal" else (240 if sname == "libero_10" else 165)
        n_ok = 0

        for ep_local, init_i in enumerate(init_list):
            assert init_i not in (3, 9), "Eval leakage guard!"
            env.seed(500 + task_idx * 31 + ep_local)
            env.reset()
            obs = env.set_init_state(init_states[init_i % len(init_states)])

            jepa_mpc = UniversalJEPAMPC(action_scale=0.05, cem_samples=24, cem_elites=5, cem_iters=2, horizon=4)
            ctrl = LiberoPolicyController(env, jepa_mpc)
            ctrl.reset()

            exo_clean, wr_clean = [], []
            exo_aug, wr_aug = [], []
            proprios, actions = [], []
            success = False

            for _ in range(max_steps):
                ec = obs["agentview_image"][::-1].copy()
                wc = obs["robot0_eye_in_hand_image"][::-1].copy()
                exo_clean.append(ec)
                wr_clean.append(wc)
                # Real pixel-space corruption on both views (plus occasional single-cam blackout)
                exo_aug.append(domain_randomize_rgb(ec, rng, allow_blackout=True))
                wr_aug.append(domain_randomize_rgb(wc, rng, allow_blackout=True))
                proprios.append(extract_proprio9(obs))

                act, _ = ctrl.step(obs)
                actions.append(np.asarray(act, dtype=np.float32).ravel()[:7])
                obs, _, done, _ = env.step(act)
                if env.check_success():
                    success = True
                    ec2 = obs["agentview_image"][::-1].copy()
                    wc2 = obs["robot0_eye_in_hand_image"][::-1].copy()
                    exo_clean.append(ec2)
                    wr_clean.append(wc2)
                    exo_aug.append(domain_randomize_rgb(ec2, rng, allow_blackout=False))
                    wr_aug.append(domain_randomize_rgb(wc2, rng, allow_blackout=False))
                    proprios.append(extract_proprio9(obs))
                    actions.append(np.zeros(7, dtype=np.float32))
                    break
                if done:
                    break

            if success:
                n_ok += 1
            f_ec = vis_enc.encode_images(exo_clean, batch_size=64)
            f_wc = vis_enc.encode_images(wr_clean, batch_size=64)
            f_ea = vis_enc.encode_images(exo_aug, batch_size=64)
            f_wa = vis_enc.encode_images(wr_aug, batch_size=64)

            paired_eps.append(
                {
                    "task_idx": task_idx,
                    "task_spec": f"{sname}:{tid}",
                    "language": task.language,
                    "split": "train",
                    "success": success,
                    "vis_dual": torch.from_numpy(np.concatenate([f_ec, f_wc], axis=1)),
                    "vis_corrupt": torch.from_numpy(np.concatenate([f_ea, f_wa], axis=1)),
                    "proprio": torch.from_numpy(np.stack(proprios)),
                    "actions": torch.from_numpy(np.stack(actions)),
                    "text_emb": torch.from_numpy(text_emb),
                }
            )
        env.close()
        print(
            f"  [Paired-RGB {task_idx + 1}/8] {sname}:{tid} | eps={len(init_list)} solved={n_ok}/{len(init_list)}",
            flush=True,
        )

    print(f"[Robust-JEPA] Collected {len(paired_eps)} paired clean/corrupt episodes in {time.perf_counter() - t0:.1f}s", flush=True)
    return paired_eps


def build_paired_windows(episodes: List[Dict[str, Any]], horizon: int = HORIZON) -> Dict[str, torch.Tensor]:
    """Build sliding windows keeping clean and pixel-corrupted visual features aligned."""
    vis_t, vis_ct, pro_t, act_seq, prev_a = [], [], [], [], []
    vis_f, vis_cf, pro_f, act_next = [], [], [], []
    vis_k1, vis_k4, vis_k8, vis_k12 = [], [], [], []
    pro_k1, pro_k4, pro_k8, pro_k12 = [], [], [], []
    txt_e, t_ids = [], []

    for ep in episodes:
        if ep.get("split") != "train":
            continue
        T = ep["vis_dual"].shape[0]
        if T <= horizon + 2:
            continue
        vis = ep["vis_dual"]
        vis_c = ep.get("vis_corrupt", vis)
        pro = ep["proprio"]
        act = ep["actions"]
        te = ep["text_emb"]
        tid = int(ep["task_idx"])

        # Keep stride=1 for paired/successful demos, stride=2 for longer unsuccessful rollouts
        stride = 1 if ep.get("success", True) else 2
        for t in range(0, T - horizon - 1, stride):
            t_end = t + horizon
            a_next = torch.zeros(horizon, act.shape[1], dtype=torch.float32)
            rem = min(horizon, T - t_end)
            if rem > 0:
                a_next[:rem] = act[t_end : t_end + rem]

            vis_t.append(vis[t])
            vis_ct.append(vis_c[t])
            pro_t.append(pro[t])
            act_seq.append(act[t:t_end])
            prev_a.append(act[t - 1] if t > 0 else torch.zeros(act.shape[1]))

            vis_f.append(vis[t_end])
            vis_cf.append(vis_c[t_end])
            pro_f.append(pro[t_end])
            act_next.append(a_next)

            vis_k1.append(vis[t + 1])
            pro_k1.append(pro[t + 1])
            vis_k4.append(vis[t + 4])
            pro_k4.append(pro[t + 4])
            vis_k8.append(vis[t + 8])
            pro_k8.append(pro[t + 8])
            vis_k12.append(vis[t + 12])
            pro_k12.append(pro[t + 12])

            txt_e.append(te)
            t_ids.append(tid)

    return {
        "vis_t": torch.stack(vis_t),
        "vis_ct": torch.stack(vis_ct),
        "pro_t": torch.stack(pro_t),
        "act_seq": torch.stack(act_seq),
        "prev_act": torch.stack(prev_a),
        "vis_f": torch.stack(vis_f),
        "vis_cf": torch.stack(vis_cf),
        "pro_f": torch.stack(pro_f),
        "act_next": torch.stack(act_next),
        "vis_k1": torch.stack(vis_k1),
        "pro_k1": torch.stack(pro_k1),
        "vis_k4": torch.stack(vis_k4),
        "pro_k4": torch.stack(pro_k4),
        "vis_k8": torch.stack(vis_k8),
        "pro_k8": torch.stack(pro_k8),
        "vis_k12": torch.stack(vis_k12),
        "pro_k12": torch.stack(pro_k12),
        "text_emb": torch.stack(txt_e),
        "task_id": torch.tensor(t_ids, dtype=torch.long),
    }


def load_matching_human_train_episodes(human_shard_path: Path) -> List[Dict[str, Any]]:
    """Load strictly `train`-split successful demos from `sim_libero_human.pt` matching the 8 tasks."""
    if not human_shard_path.is_file():
        return []
    spec_to_idx = {f"{s}:{t}": i for i, (s, t) in enumerate(LIBERO_BENCH_TASKS)}
    blob = torch.load(human_shard_path, map_location="cpu", weights_only=False)
    out = []
    for ep in blob.get("episodes", []):
        if ep.get("split") != "train" or not ep.get("success", False):
            continue
        spec = ep.get("task_spec")
        if spec not in spec_to_idx:
            continue
        # Normalize vis_dual / proprio (9-D) / actions (7-D) to float32 CPU
        out.append(
            {
                "task_idx": spec_to_idx[spec],
                "task_spec": spec,
                "language": ep["language"],
                "split": "train",
                "success": True,
                "vis_dual": ep["vis_dual"].float()[:, :896],
                "vis_corrupt": ep["vis_dual"].float()[:, :896],
                "proprio": ep["proprio"].float()[:, :9],
                "actions": ep["actions"].float()[:, :7],
                "text_emb": ep["text_emb"].float()[:768],
            }
        )
    print(f"[Robust-JEPA] Loaded {len(out)} train-split human LIBERO demos from {human_shard_path.name}", flush=True)
    return out


def _feature_domain_aug(v_clean: torch.Tensor, v_corr: torch.Tensor) -> torch.Tensor:
    """Static-shape branchless domain augmentation (zero MPS dynamic-index shader recompiles!)."""
    B = v_clean.shape[0]
    device = v_clean.device
    has_real = ((v_corr - v_clean).abs().sum(dim=-1) > 1e-4).unsqueeze(-1)

    r_mode = torch.rand((B, 1), device=device)
    use_real = (r_mode < 0.72) & has_real
    v_base = torch.where(use_real, v_corr, v_clean)

    # Calibrated structured noise matching sigma=18 pixel corruption for clean-only rows
    use_syn = (~use_real) & (r_mode < 0.88)
    syn_scale = torch.empty((B, 1), device=device).uniform_(0.025, 0.068)
    mild_scale = torch.full((B, 1), 0.014, device=device)
    noise_scale = torch.where(use_real, torch.zeros_like(syn_scale), torch.where(use_syn, syn_scale, mild_scale))
    v_out = v_base + torch.randn_like(v_base) * noise_scale

    # Static-shape single-view random attenuation (simulates 1-cam occlusion / blackout slip-through)
    drop_r = torch.rand((B, 1), device=device)
    exo_drop = drop_r < 0.08
    wr_drop = (drop_r >= 0.08) & (drop_r < 0.16)
    v_exo = torch.where(exo_drop, v_out[:, :448] * 0.15 + 0.04 * torch.randn_like(v_out[:, :448]), v_out[:, :448])
    v_wr = torch.where(wr_drop, v_out[:, 448:] * 0.15 + 0.04 * torch.randn_like(v_out[:, 448:]), v_out[:, 448:])
    return torch.cat([v_exo, v_wr], dim=-1)


def train_robust_m3(
    model: KinesisJEPAv2,
    train_data: Dict[str, torch.Tensor],
    verb_data: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 55,
    batch_size: int = 192,
    lr: float = 1.0e-3,
) -> Dict[str, Any]:
    torch.manual_seed(42)
    model = model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.08)

    N = train_data["vis_t"].shape[0]
    NV = verb_data["vis_start"].shape[0]
    t0 = time.perf_counter()
    loss_curve: List[float] = []

    # Preload tensors onto MPS/CUDA once (~120MB total) for zero per-batch PCIe/UMA copy overhead
    td = {k: v.to(device) for k, v in train_data.items()}
    vd = {k: v.to(device) for k, v in verb_data.items()}

    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        ep_loss = 0.0
        n_batches = 0

        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            if idx.shape[0] < 8:
                continue

            vt = td["vis_t"][idx]
            vct = td["vis_ct"][idx]
            pt = td["pro_t"][idx]
            aseq = model.norm_action(td["act_seq"][idx])
            vf = td["vis_f"][idx]
            vcf = td["vis_cf"][idx]
            pf = td["pro_f"][idx]
            anext = model.norm_action(td["act_next"][idx])
            vk1, pk1 = td["vis_k1"][idx], td["pro_k1"][idx]
            vk4, pk4 = td["vis_k4"][idx], td["pro_k4"][idx]
            vk8, pk8 = td["vis_k8"][idx], td["pro_k8"][idx]
            vk12, pk12 = td["vis_k12"][idx], td["pro_k12"][idx]
            te = td["text_emb"][idx]
            tid = td["task_id"][idx]

            # Paired corrupted + clean inputs
            vt_aug = _feature_domain_aug(vt, vct)
            vf_aug = _feature_domain_aug(vf, vcf)
            pt_aug = pt + 0.008 * torch.randn_like(pt)
            pf_aug = pf + 0.008 * torch.randn_like(pf)

            # Verb clips for ZT-CTA bidirectional reversal
            vidx = torch.randint(0, NV, (min(48, NV),), device=device)
            v_vs = vd["vis_start"][vidx]
            v_ps = vd["pro_start"][vidx]
            v_ve = vd["vis_end"][vidx]
            v_pe = vd["pro_end"][vidx]
            v_te = vd["text_emb"][vidx]

            opt.zero_grad(set_to_none=True)

            # Online context representations from BOTH corrupted & clean streams
            z_t_aug = model.encode(vt_aug, pt_aug)
            z_f_aug = model.encode(vf_aug, pf_aug)
            z_t_clean = model.encode(vt, pt)

            # Stop-gradient EMA clean targets ALWAYS!
            with torch.no_grad():
                z_t_tgt = model.encode_target(vt, pt)
                z_f_tgt = model.encode_target(vf, pf)
                z_k1_tgt = model.encode_target(vk1, pk1)
                z_k4_tgt = model.encode_target(vk4, pk4)
                z_k8_tgt = model.encode_target(vk8, pk8)
                z_k12_tgt = model.encode_target(vk12, pk12)

            # 1. Visual-Invariance Clean-Target Distillation!
            cos_inv_t = 1.0 - F.cosine_similarity(z_t_aug.float(), z_t_tgt.float(), dim=-1).mean()
            cos_inv_f = 1.0 - F.cosine_similarity(z_f_aug.float(), z_f_tgt.float(), dim=-1).mean()
            loss_inv = (
                F.mse_loss(z_t_aug, z_t_tgt)
                + F.mse_loss(z_f_aug, z_f_tgt)
                + 1.5 * (cos_inv_t + cos_inv_f)
            )

            # 2. Roll-JEPA 4x4 factorized BPTT rollout from corrupted view -> clean EMA future targets
            rollout = model.rollout_latent(z_t_aug, aseq)
            loss_1step = F.mse_loss(rollout[0], z_k1_tgt)
            loss_bptt = (
                0.25 * F.mse_loss(rollout[3], z_k4_tgt)
                + 0.35 * F.mse_loss(rollout[7], z_k8_tgt)
                + 0.45 * F.mse_loss(rollout[11], z_k12_tgt)
                + 1.00 * F.mse_loss(rollout[15], z_f_tgt)
            )

            # 3. ZT-CTA Centered Tangent Alignment on LIBERO displacements + bidirectional verbs
            m_lib_t, sem_lib_t = model.predict_tangent(z_t_aug, te)
            m_lib_f, _ = model.predict_tangent(z_f_aug, te)
            m_lib_c, _ = model.predict_tangent(z_t_clean, te)
            t_lib = tangent_hybrid_loss(m_lib_t, (z_k12_tgt - z_t_tgt), sem_fiber=sem_lib_t)

            z_vs = model.encode(v_vs, v_ps)
            with torch.no_grad():
                z_ve_tgt = model.encode_target(v_ve, v_pe)
            m_verb, sem_verb = model.predict_tangent(z_vs, v_te)
            t_verb = tangent_hybrid_loss(
                m_verb,
                (z_ve_tgt - z_vs.detach()),
                sem_fiber=sem_verb,
                w_cos=2.2,
                w_l1=0.6,
                w_norm=0.3,
                w_cka=1.0,
                w_pair=1.5,
            )

            # 4. Dual-endpoint Action Chunk Actor from BOTH corrupted AND clean latents
            text_c = model.text_cond(F.normalize(te.float(), dim=-1))
            task_c = model.task_embedding(tid.clamp(0, 15))
            cond_t = 0.45 * m_lib_t.detach() + text_c + task_c
            cond_f = 0.45 * m_lib_f.detach() + text_c + task_c
            cond_c = 0.45 * m_lib_c.detach() + text_c + task_c
            a_hat_t = model.intent_actor(z_t_aug, cond_t, model.norm_proprio(pt_aug))
            a_hat_f = model.intent_actor(z_f_aug, cond_f, model.norm_proprio(pf_aug))
            a_hat_c = model.intent_actor(z_t_clean, cond_c, model.norm_proprio(pt))
            loss_act = F.l1_loss(a_hat_t, aseq) + 0.85 * F.l1_loss(a_hat_f, anext) + 0.80 * F.l1_loss(a_hat_c, aseq)

            # 5. Full-rank VICReg variance-covariance anti-collapse floor
            z_all = torch.cat([z_t_clean, z_t_aug, z_vs], dim=0).float()
            std = torch.sqrt(z_all.var(dim=0, unbiased=False) + 1e-4)
            var_loss = F.relu(1.0 - std).mean()
            zc = z_all - z_all.mean(dim=0, keepdim=True)
            cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
            d_cov = cov.shape[0]
            cov_loss = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / max(1, d_cov * (d_cov - 1))
            loss_vicreg = 1.6 * var_loss + 2.2 * cov_loss

            loss = (
                2.0 * loss_act
                + 0.75 * loss_inv
                + 0.80 * loss_bptt
                + 0.65 * loss_1step
                + 0.40 * t_lib["loss"]
                + 1.60 * t_verb["loss"]
                + loss_vicreg
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            model.update_ema_target(decay=0.985)
            ep_loss += float(loss.item())
            n_batches += 1

        sched.step()
        avg_loss = ep_loss / max(1, n_batches)
        loss_curve.append(round(avg_loss, 4))
        elapsed = time.perf_counter() - t0
        if (ep + 1) % 2 == 0 or ep == 0 or ep == epochs - 1:
            print(
                f"  [Epoch {ep + 1:2d}/{epochs}] loss={avg_loss:.4f} | lr={sched.get_last_lr()[0]:.5f} | wall={elapsed:.1f}s",
                flush=True,
            )

    if device.type == "mps":
        torch.mps.synchronize()
    return {
        "train_wall_s": round(time.perf_counter() - t0, 2),
        "final_loss": loss_curve[-1],
        "loss_curve": loss_curve[:: max(1, len(loss_curve) // 15)],
        "params": model.count_params(),
    }


def main() -> None:
    ds_base_path = ROOT / "jepa_lab" / "data" / "kinesis_jepa_dataset.pt"
    paired_cache_path = ROOT / "jepa_lab" / "data" / "kinesis_jepa_paired_corrupt.pt"
    human_shard_path = ROOT / "jepa_lab" / "data" / "shards" / "sim_libero_human.pt"
    ckpt_dir = ROOT / "jepa_lab" / "checkpoints"
    out_ckpt = ckpt_dir / "kinesis_jepa_v2_robust.pt"

    device_arg = "auto"
    epochs = 40
    batch_size = 384
    lr = 8.5e-4
    for arg in sys.argv[1:]:
        if arg.startswith("--device="):
            device_arg = arg.split("=", 1)[1]
        elif arg.startswith("--epochs="):
            epochs = int(arg.split("=", 1)[1])
        elif arg.startswith("--batch-size="):
            batch_size = int(arg.split("=", 1)[1])
        elif arg.startswith("--lr="):
            lr = float(arg.split("=", 1)[1])

    device = get_device() if device_arg == "auto" else torch.device(device_arg)
    print(f"[Robust-JEPA] Device={device} | epochs={epochs} | batch_size={batch_size} | lr={lr}", flush=True)

    ds = torch.load(ds_base_path, map_location="cpu", weights_only=False)
    stats = ds["stats"]
    meta = dict(ds["meta"])

    if paired_cache_path.is_file() and "--recollect" not in sys.argv:
        print(f"[Robust-JEPA] Loading cached paired corrupt dataset {paired_cache_path.name}...", flush=True)
        paired_eps = torch.load(paired_cache_path, map_location="cpu", weights_only=False)
    else:
        vis_enc = FrozenDINOv2SpatialEncoder(device=device)
        txt_enc = FrozenGroundedTextEncoder()
        paired_eps = collect_paired_corrupted_episodes(vis_enc, txt_enc, img_size=128)
        torch.save(paired_eps, paired_cache_path)

    human_eps = load_matching_human_train_episodes(human_shard_path)

    # Combine strictly train-split episodes (base + paired pixel-corrupted + human train demos)
    # Keep original val_episodes & verb_unseen_pairs 100% untouched for honest apples-to-apples offline comparison!
    base_train = [e for e in ds["episodes"] if e["split"] == "train"]
    all_train_eps = base_train + paired_eps + human_eps
    train_win = build_paired_windows(all_train_eps, horizon=HORIZON)
    val_win = build_windows(ds["episodes"], "val", horizon=HORIZON)
    verb_train = stack_verb_clips(ds["verb_train"])
    unseen_pairs = ds["verb_unseen_pairs"]

    print(
        f"[Robust-JEPA] Train windows={train_win['vis_t'].shape[0]} (base={len(base_train)}, paired_corrupt={len(paired_eps)}, human={len(human_eps)}) | "
        f"Val windows={val_win['vis_t'].shape[0]}",
        flush=True,
    )

    model = KinesisJEPAv2(stats, num_tasks=len(meta["tasks"]))
    # Warm-start from existing verified clean checkpoint so we retain all crisp clean skills + ZT-CTA!
    base_ckpt = ckpt_dir / "kinesis_jepa_v2.pt"
    if base_ckpt.is_file() and "--scratch" not in sys.argv:
        b0 = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(b0["state_dict"], strict=True)
        print(f"[Robust-JEPA] Warm-started from {base_ckpt.name}", flush=True)

    tr_info = train_robust_m3(model, train_win, verb_train, device=device, epochs=epochs, batch_size=batch_size, lr=lr)
    ev_info = evaluate_offline_4dims(model, val_win, unseen_pairs, device=device)

    meta["domain_randomized_robust"] = True
    meta["paired_corrupt_episodes"] = len(paired_eps)
    meta["human_train_episodes"] = len(human_eps)
    meta["train_windows_total"] = int(train_win["vis_t"].shape[0])

    torch.save(
        {
            "model_key": "m3_kinesis_jepa_v2",
            "display_name": "M3 · Kinesis-JEPA v2 (Domain-Randomized Robust + Latent Coasting)",
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "stats": {k: v.detach().cpu() for k, v in stats.items()},
            "meta": meta,
            "train_info": tr_info,
            "eval_offline": ev_info,
        },
        out_ckpt,
    )
    print(
        f"[Robust-JEPA] SAVED -> {out_ckpt} ({tr_info['train_wall_s']}s)\n"
        f"  cos(t+16)={ev_info['rollout_cos']['t+16']} | EffRank={ev_info['effective_rank']} | "
        f"ActMAE={ev_info['val_action_mae']} | SurpriseAUC={ev_info['surprise_auc']} | "
        f"VerbRev={ev_info['verb_reversal_acc_pct']}% | Infer={ev_info['infer_ms']}ms ({ev_info['max_hz']}Hz)",
        flush=True,
    )


if __name__ == "__main__":
    main()
