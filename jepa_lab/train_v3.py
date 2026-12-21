#!/usr/bin/env python3
"""Two-Stage Sim + Real Cross-Embodiment Training & Evaluation for Kinesis-JEPA v3.

Stage 1: Sim + Real World Model Pretraining across 7 domains (4 Real-Robot + 3 Multi-Sim):
  - Real: DROID-100 (Franka), Austin BUDS (Franka), UTokyo xArm, Taco Play (Franka, 406 NL tasks)
  - Sim:  Official LIBERO 40-task Human Demos, Meta-World MT50 (Sawyer), LIBERO MPC + Verb Clips
  - Domain-balanced 50% Real / 50% Sim sampling + Sim2Real view-dropout & feature jitter

Stage 2: Pure-Visual Closed-Loop Policy Adaptation with 30% Real-Robot Replay:
  - Adapts shared Sim+Real world representation for crisp pure-visual closed-loop Franka control
    while preserving Real-Robot world-model fidelity & zero-shot verb reversal!

Evaluates honestly vs Kinesis-JEPA v2 across:
  1. Held-out Real-Robot World Modeling (DROID, Austin BUDS, UTokyo xArm, Taco Play)
  2. Held-out Multi-Sim World Modeling (LIBERO-40, Meta-World MT50, LIBERO MPC)
  3. Zero-Shot Unseen Verb Reversal Generalization (12 unseen reversal pairs)
  4. REAL Pure-Visual Closed-Loop MuJoCo LIBERO (ZERO privileged 3D object coordinates!)
  5. Apple M3 Max MPS Inference Latency (ms / Hz)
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIBERO_REPO = ROOT / "third_party" / "LIBERO"
if LIBERO_REPO.exists() and str(LIBERO_REPO) not in sys.path:
    sys.path.insert(0, str(LIBERO_REPO))

from jepa_lab.dataset import (  # noqa: E402
    FrozenDINOv2SpatialEncoder,
    FrozenGroundedTextEncoder,
    LIBERO_BENCH_TASKS,
    _ensure_libero_config,
    extract_proprio9,
    get_device,
)
from jepa_lab.models import (  # noqa: E402
    KinesisJEPAv2,
    effective_rank,
    soft_variance_covariance_reg,
    tangent_hybrid_loss,
)
from jepa_lab.models_v3 import (  # noqa: E402
    KinesisJEPAv3,
    MAX_PROPRIO_DIM,
    NUM_DOMAINS,
)
from jepa_lab.sim_real_corpus import DOMAIN_REGISTRY, SHARDS_DIR  # noqa: E402
from jepa_lab.train_and_eval import compute_roc_auc  # noqa: E402


HORIZON = 16


# ==============================================================================
# Memory-Efficient Multi-Domain Indexed Corpus Store
# ==============================================================================

class MultiDomainCorpus:
    """Stores all 7 domain shards in flat fp16/fp32 buffers with fast window indexing."""

    def __init__(self, shards_dir: Path = SHARDS_DIR) -> None:
        self.shards_dir = shards_dir
        self.domain_meta: Dict[str, Dict[str, Any]] = {}
        self.id_to_domain: Dict[int, str] = {}

        vis_chunks: List[torch.Tensor] = []
        pro_chunks: List[torch.Tensor] = []
        act_chunks: List[torch.Tensor] = []
        ep_texts: List[torch.Tensor] = []
        episode_ends = []

        # Per-domain train & val window indices: [global_t, ep_idx, domain_id, dt_float, is_real]
        self.train_windows_by_dom: Dict[int, List[Tuple[int, int, int, float, int]]] = defaultdict(list)
        self.val_windows_by_dom: Dict[int, List[Tuple[int, int, int, float, int]]] = defaultdict(list)

        self.verb_train: List[Dict[str, Any]] = []
        self.verb_unseen_pairs: List[Dict[str, Any]] = []

        # Per-domain training stats accumulators
        dom_act_list: Dict[int, List[torch.Tensor]] = defaultdict(list)
        dom_pro_list: Dict[int, List[torch.Tensor]] = defaultdict(list)
        all_train_texts: List[torch.Tensor] = []

        global_offset = 0
        ep_global_idx = 0

        for dom_name, dom_cfg in sorted(DOMAIN_REGISTRY.items(), key=lambda kv: kv[1]["id"]):
            sp = shards_dir / f"{dom_name}.pt"
            if not sp.is_file():
                print(f"[TrainV3] WARNING: missing shard {sp}, skipping.", flush=True)
                continue
            blob = torch.load(sp, map_location="cpu", weights_only=False)
            meta = blob["meta"]
            self.domain_meta[dom_name] = meta
            did = int(dom_cfg["id"])
            self.id_to_domain[did] = dom_name

            if "verb_train" in blob:
                self.verb_train.extend(blob["verb_train"])
                for v in blob["verb_train"]:
                    all_train_texts.append(v["text_emb"].float())
            if "verb_unseen_pairs" in blob:
                self.verb_unseen_pairs.extend(blob["verb_unseen_pairs"])

            for ep in blob["episodes"]:
                vis = ep["vis_dual"].to(torch.float16)  # [T, 896]
                pro = ep["proprio"].float()             # [T, 16]
                act = ep["actions"].float()             # [T, 7]
                txt = ep["text_emb"].float()            # [768]
                T = vis.shape[0]
                if T <= HORIZON + 2:
                    continue

                vis_chunks.append(vis)
                pro_chunks.append(pro)
                act_chunks.append(act)
                ep_texts.append(txt)

                dt_val = float(ep.get("dt", meta.get("effective_dt", 0.05)))
                is_real = 1 if ep.get("is_real", dom_cfg["is_real"]) else 0
                split = ep["split"]

                if split == "train":
                    dom_act_list[did].append(act)
                    dom_pro_list[did].append(pro)
                    all_train_texts.append(txt)
                    for t_loc in range(0, T - HORIZON - 1, 1):
                        self.train_windows_by_dom[did].append((global_offset + t_loc, ep_global_idx, did, dt_val, is_real))
                else:
                    # Stride 2 on val for fast crisp evaluation
                    for t_loc in range(0, T - HORIZON - 1, 2):
                        self.val_windows_by_dom[did].append((global_offset + t_loc, ep_global_idx, did, dt_val, is_real))

                global_offset += T
                episode_ends.append(global_offset)
                ep_global_idx += 1

        self.episode_ends = torch.tensor(episode_ends, dtype=torch.long)
        self.all_vis = torch.cat(vis_chunks, dim=0)   # [N_tot, 896] fp16
        self.all_pro = torch.cat(pro_chunks, dim=0)   # [N_tot, 16] fp32
        self.all_act = torch.cat(act_chunks, dim=0)   # [N_tot, 7] fp32
        self.ep_texts = torch.stack(ep_texts, dim=0)  # [N_eps, 768] fp32

        # Compute per-domain train-only normalization stats (zero leakage!)
        act_mean = torch.zeros(NUM_DOMAINS, 7, dtype=torch.float32)
        act_std = torch.ones(NUM_DOMAINS, 7, dtype=torch.float32)
        pro_mean = torch.zeros(NUM_DOMAINS, MAX_PROPRIO_DIM, dtype=torch.float32)
        pro_std = torch.ones(NUM_DOMAINS, MAX_PROPRIO_DIM, dtype=torch.float32)

        for did in range(NUM_DOMAINS):
            if did in dom_act_list:
                a_cat = torch.cat(dom_act_list[did], dim=0)
                p_cat = torch.cat(dom_pro_list[did], dim=0)
                act_mean[did] = a_cat.mean(dim=0)
                act_std[did] = a_cat.std(dim=0).clamp_min(0.05)
                pro_mean[did] = p_cat.mean(dim=0)
                pro_std[did] = p_cat.std(dim=0).clamp_min(0.05)

        # Share LIBERO canonical action/proprio stats between sim_libero_human (4) & sim_libero_kinesis (6)
        # so closed-loop live LIBERO uses a single consistent normalization across both!
        if 4 in dom_act_list and 6 in dom_act_list:
            lib_a = torch.cat(dom_act_list[4] + dom_act_list[6], dim=0)
            lib_p = torch.cat(dom_pro_list[4] + dom_pro_list[6], dim=0)
            for did in (4, 6):
                act_mean[did] = lib_a.mean(dim=0)
                act_std[did] = lib_a.std(dim=0).clamp_min(0.05)
                pro_mean[did] = lib_p.mean(dim=0)
                pro_std[did] = lib_p.std(dim=0).clamp_min(0.05)

        text_mean = F.normalize(torch.stack(all_train_texts, dim=0), dim=-1).mean(dim=0)
        self.domain_stats = {
            "act_mean": act_mean,
            "act_std": act_std,
            "pro_mean": pro_mean,
            "pro_std": pro_std,
            "text_mean": text_mean,
        }

        # Stack verb train clips for fast GPU sampling
        self.verb_train_tensors = {
            "vis_start": torch.stack([v["vis_start"].float() for v in self.verb_train]),
            "pro_start": torch.stack([v["proprio_start"].float() for v in self.verb_train]),
            "vis_end": torch.stack([v["vis_end"].float() for v in self.verb_train]),
            "pro_end": torch.stack([v["proprio_end"].float() for v in self.verb_train]),
            "text_emb": torch.stack([v["text_emb"].float() for v in self.verb_train]),
            "domain_id": torch.tensor([int(v.get("domain_id", 6)) for v in self.verb_train], dtype=torch.long),
        }

        # Convert per-domain window lists to compact numpy arrays for microsecond sampling
        self.train_arr_by_dom: Dict[int, np.ndarray] = {}
        self.val_arr_by_dom: Dict[int, np.ndarray] = {}
        for did, wlist in self.train_windows_by_dom.items():
            self.train_arr_by_dom[did] = np.asarray(wlist, dtype=np.float64)
        for did, wlist in self.val_windows_by_dom.items():
            self.val_arr_by_dom[did] = np.asarray(wlist, dtype=np.float64)

        self.real_dom_ids = [did for did, name in self.id_to_domain.items() if DOMAIN_REGISTRY[name]["is_real"] and did in self.train_arr_by_dom]
        self.sim_dom_ids = [did for did, name in self.id_to_domain.items() if not DOMAIN_REGISTRY[name]["is_real"] and did in self.train_arr_by_dom]

    def gather_batch(self, rows: np.ndarray, device: torch.device) -> Dict[str, torch.Tensor]:
        """Gather a full 16-step transition batch from flat buffers in <0.5ms."""
        t_idx = torch.from_numpy(rows[:, 0].astype(np.int64))
        ep_idx = torch.from_numpy(rows[:, 1].astype(np.int64))
        dom_id = torch.from_numpy(rows[:, 2].astype(np.int64))
        dt_t = torch.from_numpy(rows[:, 3].astype(np.float32))

        B = len(t_idx)
        offsets = torch.arange(HORIZON, dtype=torch.long).unsqueeze(0)  # [1, 16]
        seq_idx = t_idx.unsqueeze(1) + offsets  # [B, 16]
        # The second chunk can extend beyond this episode. Never train on its neighbour.
        next_idx = seq_idx + HORIZON
        ends = self.episode_ends[ep_idx, None]
        valid = next_idx < ends
        next_idx = torch.minimum(next_idx, ends - 1)

        return {
            "vis_t": self.all_vis[t_idx].float().to(device),
            "pro_t": self.all_pro[t_idx].to(device),
            "act_seq": self.all_act[seq_idx].to(device),
            "act_next": self.all_act[next_idx].to(device),
            "act_next_valid": valid.to(device),
            "vis_k1": self.all_vis[t_idx + 1].float().to(device),
            "pro_k1": self.all_pro[t_idx + 1].to(device),
            "vis_k4": self.all_vis[t_idx + 4].float().to(device),
            "pro_k4": self.all_pro[t_idx + 4].to(device),
            "vis_k8": self.all_vis[t_idx + 8].float().to(device),
            "pro_k8": self.all_pro[t_idx + 8].to(device),
            "vis_k12": self.all_vis[t_idx + 12].float().to(device),
            "pro_k12": self.all_pro[t_idx + 12].to(device),
            "vis_f": self.all_vis[t_idx + HORIZON].float().to(device),
            "pro_f": self.all_pro[t_idx + HORIZON].to(device),
            "text_emb": self.ep_texts[ep_idx].to(device),
            "domain_id": dom_id.to(device),
            "dt": dt_t.to(device),
        }

    def sample_balanced_batch(
        self,
        rng: np.random.Generator,
        batch_size: int,
        domain_weights: Dict[int, float],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Sample a domain-weighted batch across Real + Sim domains."""
        dids = [d for d in domain_weights if d in self.train_arr_by_dom and len(self.train_arr_by_dom[d]) > 0]
        w = np.asarray([domain_weights[d] for d in dids], dtype=np.float64)
        w = w / w.sum()
        counts = rng.multinomial(batch_size, w)
        picked = []
        for did, cnt in zip(dids, counts):
            if cnt <= 0:
                continue
            arr = self.train_arr_by_dom[did]
            sel = rng.integers(0, len(arr), size=int(cnt))
            picked.append(arr[sel])
        rows = np.concatenate(picked, axis=0)
        rng.shuffle(rows)
        return self.gather_batch(rows, device)


# ==============================================================================
# Sim2Real Visual Robustness Augmentation (Feature Jitter + Camera Dropout)
# ==============================================================================

def augment_dual_view(vis: torch.Tensor, noise_std: float = 0.04, cam_drop_prob: float = 0.10) -> torch.Tensor:
    out = vis + torch.randn_like(vis) * noise_std
    if cam_drop_prob > 0.0:
        B = out.shape[0]
        drop_mask = torch.rand(B, device=out.device) < cam_drop_prob
        if drop_mask.any():
            which_cam = torch.rand(B, device=out.device) < 0.5
            # Zero out Exo on half, Wrist on half of dropped samples
            m_exo = drop_mask & which_cam
            m_wri = drop_mask & (~which_cam)
            if m_exo.any():
                out[m_exo, :448] = 0.0
            if m_wri.any():
                out[m_wri, 448:] = 0.0
    return out


# ==============================================================================
# Stage 1 (World Model Pretraining) & Stage 2 (Pure-Visual Policy Adaptation)
# ==============================================================================

def run_training_stage(
    model: KinesisJEPAv3,
    corpus: MultiDomainCorpus,
    device: torch.device,
    stage_name: str,
    domain_weights: Dict[int, float],
    epochs: int,
    steps_per_epoch: int,
    batch_size: int,
    lr: float,
    w_action: float,
    w_dyn: float,
    w_step1: float,
    w_verb: float,
    w_vicreg: float,
    ema_decay: float = 0.99,
    seed: int = 42,
    w_contrast: float = 0.0,
    w_spread: float = 0.0,
    monitor_auxiliary: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = model.to(device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.06)

    vb = corpus.verb_train_tensors
    NV = vb["vis_start"].shape[0]

    t0 = time.perf_counter()
    loss_curve: List[float] = []
    extra_curve = []
    print(f"\n[TrainV3] === {stage_name} | epochs={epochs} × {steps_per_epoch} steps (B={batch_size}, lr={lr}) ===", flush=True)

    for ep in range(epochs):
        ep_loss = 0.0
        ep_act = 0.0
        ep_dyn = 0.0
        ep_verb = 0.0
        ep_contrast = ep_spread = 0.

        for _ in range(steps_per_epoch):
            batch = corpus.sample_balanced_batch(rng, batch_size, domain_weights, device)
            vt = batch["vis_t"]
            pt = batch["pro_t"]
            did = batch["domain_id"]
            dt_b = batch["dt"]
            aseq = model.norm_action(batch["act_seq"], did)
            anext = model.norm_action(batch["act_next"], did)
            te = batch["text_emb"]

            # Sim2Real robustness augmentations on online encoder inputs
            vt_aug = augment_dual_view(vt, noise_std=0.04, cam_drop_prob=0.10)
            pt_aug = pt + torch.randn_like(pt) * 0.012
            vf_aug = augment_dual_view(batch["vis_f"], noise_std=0.03, cam_drop_prob=0.05)

            opt.zero_grad(set_to_none=True)

            # 1) Encode current & future online states + EMA stop-grad targets
            z_t = model.encode(vt_aug, pt_aug, did)
            z_f_online = model.encode(vf_aug, batch["pro_f"], did)

            with torch.no_grad():
                z_tgt1 = model.encode_target(batch["vis_k1"], batch["pro_k1"], did)
                z_tgt4 = model.encode_target(batch["vis_k4"], batch["pro_k4"], did)
                z_tgt8 = model.encode_target(batch["vis_k8"], batch["pro_k8"], did)
                z_tgt12 = model.encode_target(batch["vis_k12"], batch["pro_k12"], did)
                z_tgt16 = model.encode_target(batch["vis_f"], batch["pro_f"], did)

            # 2) Roll-JEPA 4x4 factorized BPTT multi-step rollout + crisp 1-step dynamics
            rollout = model.rollout_latent(z_t, aseq, did, dt_b)
            loss_step1 = F.smooth_l1_loss(rollout[0], z_tgt1, beta=0.12)
            loss_roll = (
                0.22 * F.smooth_l1_loss(rollout[3], z_tgt4, beta=0.12)
                + 0.24 * F.smooth_l1_loss(rollout[7], z_tgt8, beta=0.12)
                + 0.24 * F.smooth_l1_loss(rollout[11], z_tgt12, beta=0.12)
                + 0.30 * F.smooth_l1_loss(rollout[15], z_tgt16, beta=0.12)
            )

            # 3) Full-rank VICReg variance-covariance guard across 384-D latent space
            loss_var = soft_variance_covariance_reg(torch.cat([z_t, z_f_online], dim=0), gamma=0.72)

            # 4) ZT-CTA Language Tangent Alignment:
            #    (a) MuJoCo bidirectional verb clips + (b) real-robot/sim 16-step NL transitions!
            vidx = torch.randint(0, NV, (min(48, NV),))
            v_vs = vb["vis_start"][vidx].to(device)
            v_ps = vb["pro_start"][vidx].to(device)
            v_ve = vb["vis_end"][vidx].to(device)
            v_pe = vb["pro_end"][vidx].to(device)
            v_te = vb["text_emb"][vidx].to(device)
            v_did = vb["domain_id"][vidx].to(device)

            with torch.no_grad():
                z_vs = model.encode_target(v_vs, v_ps, v_did)
                z_ve = model.encode_target(v_ve, v_pe, v_did)
            m_v, sem_v = model.predict_tangent(z_vs, v_te)
            tan_verb = tangent_hybrid_loss(m_v, (z_ve - z_vs).detach(), sem_fiber=sem_v)

            # Also train ZT-CTA on real-robot/sim 16-step semantic displacement (Taco Play 406 NL + DROID + LIBERO!)
            m_ep, sem_ep = model.predict_tangent(z_t.detach(), te)
            tan_ep = tangent_hybrid_loss(m_ep, (z_tgt16 - z_t.detach()).detach(), sem_fiber=sem_ep)
            loss_tangent = 0.72 * tan_verb["loss"] + 0.28 * tan_ep["loss"]

            # 5) Dual-endpoint causal-confusion-free action chunk anchoring
            d_emb_a = model.actor_domain_emb(did)
            cond_t = 0.40 * m_ep.detach() + model.text_cond(F.normalize(te.float(), dim=-1))
            a_hat_t = model.intent_actor(z_t, cond_t, model.norm_proprio(pt_aug, did), d_emb_a)
            m_f, _ = model.predict_tangent(z_f_online.detach(), te)
            cond_f = 0.40 * m_f.detach() + model.text_cond(F.normalize(te.float(), dim=-1))
            a_hat_f = model.intent_actor(z_f_online, cond_f, model.norm_proprio(batch["pro_f"], did), d_emb_a)

            # Weight early steps slightly higher for crisp closed-loop H_exec=4 accuracy
            step_w = torch.linspace(1.35, 0.75, HORIZON, device=device).view(1, HORIZON, 1)
            mask = batch["act_next_valid"]
            next_error = (a_hat_f - anext).abs().mean(dim=-1)
            future_loss = (next_error * mask).sum() / mask.sum().clamp_min(1)
            loss_act = (F.l1_loss(a_hat_t, aseq, reduction="none") * step_w).mean() + 0.45 * future_loss

            loss = (
                w_action * loss_act
                + w_dyn * loss_roll
                + w_step1 * loss_step1
                + w_verb * loss_tangent
                + w_vicreg * loss_var
            )

            if w_contrast or w_spread or monitor_auxiliary:
                from jepa_lab.contrast_v3 import contrast_terms, spread_loss
                # Also draw negatives and dropout masks in the zero-weight control
                # so subsequent augmentations use the same random stream.
                if w_contrast or monitor_auxiliary:
                    nce = contrast_terms(model, z_t, batch, aseq, rollout,
                                         {1: z_tgt1, 4: z_tgt4, 16: z_tgt16})
                    loss = loss + w_contrast * nce
                    ep_contrast += nce.detach().item()
                if w_spread or monitor_auxiliary:
                    spread = .5 * (spread_loss(z_t, did) + spread_loss(z_f_online, did))
                    loss = loss + w_spread * spread
                    ep_spread += spread.detach().item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            model.update_ema_target(decay=ema_decay)

            ep_loss += float(loss.item())
            ep_act += float(loss_act.item())
            ep_dyn += float((loss_roll + loss_step1).item())
            ep_verb += float(loss_tangent.item())

        avg_loss = ep_loss / steps_per_epoch
        loss_curve.append(round(avg_loss, 4))
        if w_contrast or w_spread or monitor_auxiliary:
            extra_curve.append(dict(contrast=ep_contrast/steps_per_epoch, spread=ep_spread/steps_per_epoch))
        if (ep + 1) % max(1, epochs // 5) == 0 or ep == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"  [{stage_name}] ep {ep+1:2d}/{epochs} ({elapsed:5.1f}s) | "
                f"loss={avg_loss:.4f} (act={ep_act/steps_per_epoch:.4f}, dyn={ep_dyn/steps_per_epoch:.4f}, verb={ep_verb/steps_per_epoch:.4f})",
                flush=True,
            )

    if device.type == "mps":
        torch.mps.synchronize()
    return {
        "stage": stage_name,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "train_wall_s": round(time.perf_counter() - t0, 1),
        "final_loss": loss_curve[-1],
        "loss_curve": loss_curve,
        "auxiliary": extra_curve,
    }


# ==============================================================================
# Comprehensive Per-Domain Real-Robot & Sim Offline Evaluation
# ==============================================================================

@torch.no_grad()
def evaluate_v3_per_domain(
    model: KinesisJEPAv3,
    corpus: MultiDomainCorpus,
    device: torch.device,
    max_val_per_dom: int = 512,
) -> Dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(7)
    per_domain: Dict[str, Dict[str, Any]] = {}

    for did, dom_name in sorted(corpus.id_to_domain.items()):
        arr = corpus.val_arr_by_dom.get(did)
        if arr is None or len(arr) < 12:
            continue
        if len(arr) > max_val_per_dom:
            sel = np.linspace(0, len(arr) - 1, max_val_per_dom, dtype=int)
            arr = arr[sel]
        batch = corpus.gather_batch(arr, device)
        vt, pt, did_t, dt_b = batch["vis_t"], batch["pro_t"], batch["domain_id"], batch["dt"]
        aseq = model.norm_action(batch["act_seq"], did_t)
        te = batch["text_emb"]

        z_t = model.encode(vt, pt, did_t)
        rollout = model.rollout_latent(z_t, aseq, did_t, dt_b)

        z_gt = {
            1: model.encode_target(batch["vis_k1"], batch["pro_k1"], did_t),
            4: model.encode_target(batch["vis_k4"], batch["pro_k4"], did_t),
            8: model.encode_target(batch["vis_k8"], batch["pro_k8"], did_t),
            12: model.encode_target(batch["vis_k12"], batch["pro_k12"], did_t),
            16: model.encode_target(batch["vis_f"], batch["pro_f"], did_t),
        }
        cos_map = {}
        for k in (1, 4, 8, 12, 16):
            cos_map[f"t+{k}"] = round(float(F.cosine_similarity(rollout[k - 1], z_gt[k], dim=-1).mean().item()), 4)

        eff_rank = round(effective_rank(z_t), 2)
        noise = torch.randn_like(vt) * 0.18
        eff_rank_ood = round(effective_rank(model.encode(vt + noise, pt, did_t)), 2)

        # Action MAE (real denormalized units!)
        a_pred = model.denorm_action(model.predict_action_chunk(vt, pt, te, did_t), did_t)
        act_mae = round(float((a_pred - batch["act_seq"]).abs().mean().item()), 4)
        act_mae1 = round(float((a_pred[:, 0] - batch["act_seq"][:, 0]).abs().mean().item()), 4)

        # Real-World / Sim Visual Surprise ROC-AUC (scene-teleport + action-slip)
        z_pred1 = rollout[0]
        z_gt1 = z_gt[1]
        err_norm = (z_pred1 - z_gt1).pow(2).mean(dim=-1).sqrt().cpu().numpy()
        shift_idx = torch.roll(torch.arange(len(vt), device=device), shifts=max(5, len(vt) // 3))
        err_tp = (z_pred1 - z_gt1[shift_idx]).pow(2).mean(dim=-1).sqrt().cpu().numpy()
        z_pred_mm = model.rollout_latent(z_t, -aseq, did_t, dt_b)[0]
        err_mm = (z_pred_mm - z_gt1).pow(2).mean(dim=-1).sqrt().cpu().numpy()

        auc_tp = round(compute_roc_auc(np.concatenate([np.zeros(len(err_norm)), np.ones(len(err_tp))]), np.concatenate([err_norm, err_tp])), 4)
        auc_mm = round(compute_roc_auc(np.concatenate([np.zeros(len(err_norm)), np.ones(len(err_mm))]), np.concatenate([err_norm, err_mm])), 4)
        auc_avg = round(0.5 * (auc_tp + auc_mm), 4)

        per_domain[dom_name] = {
            "is_real": DOMAIN_REGISTRY[dom_name]["is_real"],
            "robot": DOMAIN_REGISTRY[dom_name]["robot"],
            "val_windows": len(arr),
            "rollout_cos": cos_map,
            "effective_rank": eff_rank,
            "effective_rank_ood": eff_rank_ood,
            "val_action_mae": act_mae,
            "val_action_mae_step1": act_mae1,
            "surprise_auc": auc_avg,
            "surprise_auc_teleport": auc_tp,
            "surprise_auc_slip": auc_mm,
        }

    # Zero-shot Unseen Verb Reversal Generalization (exact same 12 unseen pairs as v2!)
    rev_hits = 0
    anti_hits = 0
    unseen_cos, mutual_cos = [], []
    for pair in corpus.verb_unseen_pairs:
        did_v = torch.tensor([int(pair.get("domain_id", 6))], dtype=torch.long, device=device)
        z0 = model.encode(pair["vis_start"].float().unsqueeze(0).to(device), pair["proprio_start"].float().unsqueeze(0).to(device), did_v)
        za = model.encode(pair["vis_end_a"].float().unsqueeze(0).to(device), pair["proprio_end_a"].float().unsqueeze(0).to(device), did_v)
        zb = model.encode(pair["vis_end_b"].float().unsqueeze(0).to(device), pair["proprio_end_b"].float().unsqueeze(0).to(device), did_v)
        dza, dzb = za - z0, zb - z0
        ma, _ = model.predict_tangent(z0, pair["text_a"].float().unsqueeze(0).to(device))
        mb, _ = model.predict_tangent(z0, pair["text_b"].float().unsqueeze(0).to(device))

        caa = float(F.cosine_similarity(ma, dza, dim=-1).item())
        cab = float(F.cosine_similarity(ma, dzb, dim=-1).item())
        cbb = float(F.cosine_similarity(mb, dzb, dim=-1).item())
        cba = float(F.cosine_similarity(mb, dza, dim=-1).item())
        cmut = float(F.cosine_similarity(ma, mb, dim=-1).item())
        unseen_cos.extend([caa, cbb])
        mutual_cos.append(cmut)
        if cmut < 0.0:
            anti_hits += 1
        if (caa > cab) and (cbb > cba):
            rev_hits += 1

    n_pairs = max(1, len(corpus.verb_unseen_pairs))
    verb_eval = {
        "verb_reversal_acc_pct": round(100.0 * rev_hits / n_pairs, 1),
        "verb_antisym_rate_pct": round(100.0 * anti_hits / n_pairs, 1),
        "verb_unseen_cos": round(float(np.mean(unseen_cos)), 4),
        "verb_mutual_cos": round(float(np.mean(mutual_cos)), 4),
    }

    # MPS Latency Benchmark (single-frame action chunk + 16-step rollout)
    v1 = torch.zeros(1, 896, device=device)
    p1 = torch.zeros(1, MAX_PROPRIO_DIM, device=device)
    t1 = torch.zeros(1, 768, device=device)
    a1 = torch.zeros(1, HORIZON, 7, device=device)
    d1 = torch.tensor([6], dtype=torch.long, device=device)
    for _ in range(10):
        _ = model.predict_action_chunk(v1, p1, t1, d1)
        _ = model.rollout_latent(model.encode(v1, p1, d1), a1, d1)
    if device.type == "mps":
        torch.mps.synchronize()
    t_lat = time.perf_counter()
    iters = 40
    for _ in range(iters):
        _ = model.predict_action_chunk(v1, p1, t1, d1)
        _ = model.rollout_latent(model.encode(v1, p1, d1), a1, d1)
    if device.type == "mps":
        torch.mps.synchronize()
    infer_ms = round((time.perf_counter() - t_lat) * 1000.0 / iters, 2)

    # Aggregate real-robot summary
    real_doms = [v for v in per_domain.values() if v["is_real"]]
    sim_doms = [v for v in per_domain.values() if not v["is_real"]]

    def _avg(lst: List[Dict[str, Any]], fn) -> float:
        return round(float(np.mean([fn(x) for x in lst])), 4) if lst else 0.0

    return {
        "per_domain": per_domain,
        "real_robot_avg": {
            "domains": len(real_doms),
            "cos_t16": _avg(real_doms, lambda x: x["rollout_cos"]["t+16"]),
            "effective_rank": round(_avg(real_doms, lambda x: x["effective_rank"]), 2),
            "surprise_auc": _avg(real_doms, lambda x: x["surprise_auc"]),
            "val_action_mae": _avg(real_doms, lambda x: x["val_action_mae"]),
        },
        "sim_avg": {
            "domains": len(sim_doms),
            "cos_t16": _avg(sim_doms, lambda x: x["rollout_cos"]["t+16"]),
            "effective_rank": round(_avg(sim_doms, lambda x: x["effective_rank"]), 2),
            "surprise_auc": _avg(sim_doms, lambda x: x["surprise_auc"]),
            "val_action_mae": _avg(sim_doms, lambda x: x["val_action_mae"]),
        },
        **verb_eval,
        "infer_ms": infer_ms,
        "max_hz": round(1000.0 / max(infer_ms, 0.1), 1),
    }


# ==============================================================================
# REAL Pure-Visual Closed-Loop MuJoCo LIBERO Evaluation (v2 vs v3 Head-to-Head!)
# ==============================================================================

@torch.no_grad()
def evaluate_closed_loop_v2_vs_v3(
    model_v3: KinesisJEPAv3,
    device: torch.device,
    img_size: int = 128,
) -> Dict[str, Any]:
    """Run exact head-to-head pure-visual closed-loop MuJoCo LIBERO evaluation (NO privileged 3D coords!).

    Tests BOTH:
      - Standard 4-suite 8-episode protocol (exact same indices [0, 2, 4, 6] × init_states (3, 9) as v2!)
      - Extended 8-task 16-episode protocol (all 8 LIBERO_BENCH_TASKS × 2 init states)
    """
    _ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    vis_enc = FrozenDINOv2SpatialEncoder(device=device)
    txt_enc = FrozenGroundedTextEncoder()
    bench_dict = benchmark.get_benchmark_dict()

    # Load saved v2 checkpoint for exact side-by-side comparison
    v2_ckpt = ROOT / "jepa_lab" / "checkpoints" / "m3_kinesis_jepa_v2.pt"
    model_v2: Optional[KinesisJEPAv2] = None
    if v2_ckpt.is_file():
        b2 = torch.load(v2_ckpt, map_location="cpu", weights_only=False)
        model_v2 = KinesisJEPAv2(b2["stats"], num_tasks=max(8, len(b2.get("meta", {}).get("tasks", []))))
        model_v2.load_state_dict(b2["state_dict"], strict=True)
        model_v2 = model_v2.to(device).eval()

    model_v3.eval()
    results = {
        "v2_8ep": {"successes": 0, "tested": 0, "per_task": []},
        "v3_8ep": {"successes": 0, "tested": 0, "per_task": []},
        "v3_16ep_all8": {"successes": 0, "tested": 0, "per_task": []},
    }

    # Evaluate across all 8 benchmark tasks (tasks 0, 2, 4, 6 form the exact v2 8-episode head-to-head subset!)
    for tidx, (sname, tid) in enumerate(LIBERO_BENCH_TASKS):
        suite = bench_dict[sname]()
        task = suite.get_task(tid)
        init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
        init_states = torch.load(init_path, weights_only=False)
        bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        text_emb = torch.from_numpy(txt_enc.encode_texts([task.language])[0]).unsqueeze(0).to(device)
        spec = f"{sname}:{tid}"
        in_8ep = tidx in (0, 2, 4, 6)

        env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=img_size, camera_widths=img_size)
        max_steps = 220 if sname == "libero_10" else 185
        exec_horizon = 4

        def _run_model(tag: str, mdl: Any, use_v3: bool, dom_id_val: int = 4) -> Tuple[int, float]:
            solved = 0
            best_disp = 0.0
            for ep_num, init_i in enumerate((3, 9)):
                env.seed(100 + ep_num)
                env.reset()
                obs = env.set_init_state(init_states[init_i % len(init_states)])
                eef_start = obs["robot0_eef_pos"].copy()
                prev_act = torch.zeros(1, 7, device=device)
                tid_tensor = torch.tensor([tidx], dtype=torch.long, device=device)
                dom_tensor = torch.tensor([dom_id_val], dtype=torch.long, device=device)
                chunk_buf: List[np.ndarray] = []
                ep_ok = False

                for _step in range(max_steps):
                    if not chunk_buf:
                        exo_rgb = obs["agentview_image"][::-1].copy()
                        wrist_rgb = obs["robot0_eye_in_hand_image"][::-1].copy()
                        v_feat = torch.from_numpy(vis_enc.encode_dual_single(exo_rgb, wrist_rgb)).unsqueeze(0).to(device)
                        p_feat = torch.from_numpy(extract_proprio9(obs)).unsqueeze(0).to(device)
                        if use_v3:
                            a_norm = mdl.predict_action_chunk(v_feat, p_feat, text_emb, domain_ids=dom_tensor)
                            a_chunk = mdl.denorm_action(a_norm, domain_ids=dom_tensor)[0].cpu().numpy()
                        else:
                            a_norm = mdl.predict_action_chunk(v_feat, p_feat, text_emb, tid_tensor, prev_act)
                            a_chunk = mdl.denorm_action(a_norm)[0].cpu().numpy()
                        a_chunk = np.clip(a_chunk, -1.0, 1.0)
                        a_chunk[:, 6] = np.where(a_chunk[:, 6] >= 0.0, 1.0, -1.0)
                        chunk_buf = [a_chunk[j] for j in range(min(exec_horizon, len(a_chunk)))]

                    act = chunk_buf.pop(0)
                    if not use_v3:
                        prev_act = mdl.norm_action(torch.from_numpy(act).unsqueeze(0).to(device))
                    obs, _, done, _ = env.step(act)
                    best_disp = max(best_disp, float(np.linalg.norm(obs["robot0_eef_pos"] - eef_start)))
                    if env.check_success():
                        ep_ok = True
                        break
                    if done:
                        break
                if ep_ok:
                    solved += 1
            return solved, round(best_disp, 3)

        # Evaluate v3 (domain_id=4: sim_libero_human human-demo policy head, also aligned with sim_libero_kinesis!)
        v3_solved, v3_disp = _run_model("v3", model_v3, use_v3=True, dom_id_val=4)
        results["v3_16ep_all8"]["successes"] += v3_solved
        results["v3_16ep_all8"]["tested"] += 2
        results["v3_16ep_all8"]["per_task"].append({"task": spec, "language": task.language, "solved": v3_solved, "episodes": 2, "max_eef_disp_m": v3_disp})

        if in_8ep:
            results["v3_8ep"]["successes"] += v3_solved
            results["v3_8ep"]["tested"] += 2
            results["v3_8ep"]["per_task"].append({"task": spec, "solved": v3_solved, "episodes": 2, "max_eef_disp_m": v3_disp})
            if model_v2 is not None:
                v2_solved, v2_disp = _run_model("v2", model_v2, use_v3=False)
                results["v2_8ep"]["successes"] += v2_solved
                results["v2_8ep"]["tested"] += 2
                results["v2_8ep"]["per_task"].append({"task": spec, "solved": v2_solved, "episodes": 2, "max_eef_disp_m": v2_disp})
            print(f"  [Closed-Loop {spec:18s}] v3={v3_solved}/2 (disp={v3_disp}m) | v2={v2_solved if model_v2 else '-'}/2", flush=True)
        else:
            print(f"  [Closed-Loop {spec:18s}] v3={v3_solved}/2 (disp={v3_disp}m)", flush=True)

        env.close()

    for key in results:
        n = max(1, results[key]["tested"])
        results[key]["sr_pct"] = round(100.0 * results[key]["successes"] / n, 1)
    return results


def main() -> None:
    t_all = time.perf_counter()
    device = get_device()
    ckpt_dir = ROOT / "jepa_lab" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_json = ROOT / "benchmarks" / "results" / "jepa_v3_sim_real_benchmark.json"

    print("=" * 88)
    print(f"  Kinesis-JEPA v3 · Sim + Real Cross-Embodiment Training & Benchmark (device={device})")
    print("=" * 88, flush=True)

    corpus = MultiDomainCorpus(SHARDS_DIR)
    total_tr_win = sum(len(v) for v in corpus.train_arr_by_dom.values())
    total_va_win = sum(len(v) for v in corpus.val_arr_by_dom.values())
    print(f"[TrainV3] Loaded {len(corpus.domain_meta)} domains | flat frames={corpus.all_vis.shape[0]:,} | "
          f"train_windows={total_tr_win:,} | val_windows={total_va_win:,} | "
          f"verb_train={len(corpus.verb_train)} | unseen_pairs={len(corpus.verb_unseen_pairs)}", flush=True)
    for dname, dm in corpus.domain_meta.items():
        did = dm["domain_id"]
        print(f"  - [{did}] {dname:20s} ({'REAL' if dm['is_real'] else 'SIM ':4s}) | "
              f"eps={dm['episodes']:3d} | frames={dm['total_frames']:6,d} | "
              f"tr_win={len(corpus.train_arr_by_dom.get(did, [])):6,d} | va_win={len(corpus.val_arr_by_dom.get(did, [])):5,d}", flush=True)

    model = KinesisJEPAv3(corpus.domain_stats, num_domains=NUM_DOMAINS, latent_dim=384, fiber_rank=24, default_domain_id=4)
    print(f"\n[TrainV3] Initialized KinesisJEPAv3: {model.count_params():,} trainable params (~{model.count_params()/1e6:.2f}M)", flush=True)

    # ------------------------------------------------------------------
    # STAGE 1: Balanced 50% Real-Robot + 50% Multi-Sim World Model Pretraining
    # ------------------------------------------------------------------
    stage1_weights = {
        0: 0.16,  # real_droid_franka (Real Franka in-the-wild)
        1: 0.12,  # real_austin_buds (Real Franka kitchen)
        2: 0.10,  # real_utokyo_xarm (Real xArm cross-embodiment)
        3: 0.14,  # real_taco_play (Real Franka 406 NL tasks)
        4: 0.24,  # sim_libero_human (Official LIBERO 40-task human demos)
        5: 0.10,  # sim_metaworld_mt50 (MuJoCo Sawyer 15 tasks)
        6: 0.14,  # sim_libero_kinesis (Local MuJoCo LIBERO MPC)
    }
    st1_info = run_training_stage(
        model=model,
        corpus=corpus,
        device=device,
        stage_name="Stage1-SimReal-WorldModel",
        domain_weights=stage1_weights,
        epochs=38,
        steps_per_epoch=200,
        batch_size=256,
        lr=1.0e-3,
        w_action=0.80,
        w_dyn=1.10,
        w_step1=1.30,
        w_verb=0.70,
        w_vicreg=0.25,
        ema_decay=0.99,
        seed=42,
    )
    ev_stage1 = evaluate_v3_per_domain(model, corpus, device)
    print(
        f"\n[Stage 1 Eval] Real-Robot Avg: cos(t+16)={ev_stage1['real_robot_avg']['cos_t16']}, "
        f"EffRank={ev_stage1['real_robot_avg']['effective_rank']}, SurpriseAUC={ev_stage1['real_robot_avg']['surprise_auc']} | "
        f"UnseenVerbRev={ev_stage1['verb_reversal_acc_pct']}% (antisym={ev_stage1['verb_antisym_rate_pct']}%)",
        flush=True,
    )

    # Save Stage 1 World Model foundation checkpoint
    st1_ckpt = ckpt_dir / "kinesis_jepa_v3_stage1.pt"
    torch.save(
        {
            "version": "v3",
            "stage": "stage1",
            "model_key": "kinesis_jepa_v3",
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "domain_stats": {k: v.detach().cpu() for k, v in corpus.domain_stats.items()},
            "domain_meta": corpus.domain_meta,
            "train_info": st1_info,
            "eval_offline": ev_stage1,
        },
        st1_ckpt,
    )

    # ------------------------------------------------------------------
    # STAGE 2: Pure-Visual Closed-Loop Policy Adaptation + 30% Real-Robot Replay
    # ------------------------------------------------------------------
    stage2_weights = {
        0: 0.10,  # real_droid_franka replay
        1: 0.06,  # real_austin_buds replay
        2: 0.05,  # real_utokyo_xarm replay
        3: 0.09,  # real_taco_play replay (NL grounding!)
        4: 0.42,  # sim_libero_human (official human demos!)
        5: 0.06,  # sim_metaworld_mt50
        6: 0.22,  # sim_libero_kinesis
    }
    st2_info = run_training_stage(
        model=model,
        corpus=corpus,
        device=device,
        stage_name="Stage2-PolicyAdapt+RealReplay",
        domain_weights=stage2_weights,
        epochs=26,
        steps_per_epoch=150,
        batch_size=256,
        lr=3.5e-4,
        w_action=1.50,
        w_dyn=0.80,
        w_step1=1.10,
        w_verb=0.85,
        w_vicreg=0.22,
        ema_decay=0.992,
        seed=137,
    )

    print("\n[TrainV3] Running Final Per-Domain Real-Robot & Sim Offline Evaluation...", flush=True)
    ev_final = evaluate_v3_per_domain(model, corpus, device)
    for dname, dv in ev_final["per_domain"].items():
        tag = "REAL" if dv["is_real"] else "SIM "
        print(
            f"  [{tag}] {dname:20s} | cos(t+16)={dv['rollout_cos']['t+16']:.4f} | "
            f"EffRank={dv['effective_rank']:5.2f} (OOD {dv['effective_rank_ood']:5.2f}) | "
            f"SurpriseAUC={dv['surprise_auc']:.4f} (tp={dv['surprise_auc_teleport']:.4f}, slip={dv['surprise_auc_slip']:.4f}) | "
            f"ActMAE={dv['val_action_mae']:.4f}",
            flush=True,
        )
    print(
        f"  [SUMMARY] Real-Robot Avg: cos16={ev_final['real_robot_avg']['cos_t16']}, EffRank={ev_final['real_robot_avg']['effective_rank']}, "
        f"SurpriseAUC={ev_final['real_robot_avg']['surprise_auc']} | "
        f"UnseenVerbRev={ev_final['verb_reversal_acc_pct']}% (antisym={ev_final['verb_antisym_rate_pct']}%, cos={ev_final['verb_unseen_cos']}) | "
        f"MPS={ev_final['infer_ms']}ms ({ev_final['max_hz']} Hz)",
        flush=True,
    )

    print("\n[TrainV3] Running REAL Pure-Visual Closed-Loop MuJoCo LIBERO Evaluation (v2 vs v3, ZERO privileged 3D coords)...", flush=True)
    cl_eval = evaluate_closed_loop_v2_vs_v3(model, device, img_size=128)
    print(
        f"\n  [CLOSED-LOOP PURE-VISUAL] v2 (4.7k sim): {cl_eval['v2_8ep']['successes']}/{cl_eval['v2_8ep']['tested']} ({cl_eval['v2_8ep']['sr_pct']}%)  vs  "
        f"v3 (Sim+Real): {cl_eval['v3_8ep']['successes']}/{cl_eval['v3_8ep']['tested']} ({cl_eval['v3_8ep']['sr_pct']}%) | "
        f"v3 Extended All-8 Tasks: {cl_eval['v3_16ep_all8']['successes']}/{cl_eval['v3_16ep_all8']['tested']} ({cl_eval['v3_16ep_all8']['sr_pct']}%)",
        flush=True,
    )

    # Save production Kinesis-JEPA v3 checkpoint
    prod_v3_path = ckpt_dir / "kinesis_jepa_v3.pt"
    v3_blob = {
        "version": "v3",
        "model_key": "kinesis_jepa_v3",
        "display_name": "Kinesis-JEPA v3 (Cross-Embodiment Sim+Real World Model)",
        "config": {
            "num_domains": NUM_DOMAINS,
            "latent_dim": 384,
            "fiber_rank": 24,
            "default_domain_id": 4,
            "params": model.count_params(),
        },
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "domain_stats": {k: v.detach().cpu() for k, v in corpus.domain_stats.items()},
        "domain_meta": corpus.domain_meta,
        "train_stage1": st1_info,
        "train_stage2": st2_info,
        "eval_stage1": ev_stage1,
        "eval_offline": ev_final,
        "closed_loop_libero": cl_eval,
    }
    torch.save(v3_blob, prod_v3_path)

    # Save full JSON benchmark report
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "params": model.count_params(),
        "corpus": {
            "total_frames": int(corpus.all_vis.shape[0]),
            "train_windows": total_tr_win,
            "val_windows": total_va_win,
            "domains": corpus.domain_meta,
        },
        "stage1": st1_info,
        "stage2": st2_info,
        "eval_stage1": ev_stage1,
        "eval_final": ev_final,
        "closed_loop_v2_vs_v3": cl_eval,
        "checkpoint": str(prod_v3_path),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[TrainV3] Saved checkpoint -> {prod_v3_path} and report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
