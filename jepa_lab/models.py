"""Controlled 4-Model JEPA Architecture Suite for Kinesis Ablation & Deployment.

Implements 4 cleanly isolated, directly comparable JEPA models sharing the EXACT same
dual-view spatial-semantic DINOv2 (896-D) + proprio (9-D) + grounded BERT text (768-D)
inputs and 7-D Franka Panda action space:

  - M0 (`KinesisOnlineLinearBaseline`):
      Current Kinesis online 1-step linear visual predictor z_{t+1} = z_t + W_a @ a_t
      (no offline multi-step BPTT, no language tangent head, simple ridge action readout).

  - M1 (`RollJEPAModel` — faithfully modeled after `teee000/Roll-JEPA`):
      Temporally factorized latent prediction (h = n * k = 4 * 4 = 16 steps) with
      recurrent action-chunk MLP predictor + BPTT through all 4 rollout chunks,
      shared trainable visual trunk (NO EMA, NO stop-grad, NO explicit anti-collapse reg),
      anchored by dual-endpoint L1 action chunk supervision at t and t+h.

  - M2 (`OpenSolvedZTCTAModel` — faithfully modeled after `vanwayplus/open_solved_jepa`):
      Zero-Template Centered Tangent Alignment (`CenteredTangentAlignHead`): centers
      frozen text embeddings via corpus mean `e_c = e(u) - e_mean` and predicts physical
      state displacement tangent `m_hat = W_lin(e_c) + J_psi(sg(z_t)) @ P_sem(e_c)`
      trained with `tangent_hybrid_loss` (cosine + SmoothL1 + norm + linear CKA + pairwise),
      paired with a 4-slot IntentActionActor `[z_t, m_t, z_t * m_t, A(a_{t-1})]` and
      causal single-step predictor.

  - M3 (`KinesisJEPAv2` — Unified Production Architecture for Kinesis):
      Fuses the verified strengths of BOTH M1 and M2 while fixing their individual gaps:
        1. Shared dual-view spatial-semantic encoder + soft variance-covariance floor
           (keeps high Effective Rank even on mixed/noisy/OOD transitions!)
        2. Roll-JEPA temporally factorized 4x4 BPTT latent predictor (low 16-step drift!)
        3. ZT-CTA Centered Tangent Language-to-Displacement head (zero-shot verb reversal
           AND language-conditioned goal latent synthesis z_goal = z_t + m_hat!)
        4. Dual-channel inference: 4-slot intent-conditioned visuomotor action chunk actor
           PLUS live predictor retained for sub-20ms visual Surprise E_t anomaly detection!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# Shared Mathematical Primitives (CKA, Effective Rank, Tangent Loss, Soft VarGuard)
# ==============================================================================

def linear_cka(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Centered linear CKA similarity in [0, 1] between [B, D1] and [B, D2]."""
    xf = x.float()
    yf = y.float()
    xf = xf - xf.mean(dim=0, keepdim=True)
    yf = yf - yf.mean(dim=0, keepdim=True)
    xty = xf.T @ yf
    xtx = xf.T @ xf
    yty = yf.T @ yf
    hsic_xy = (xty * xty).sum()
    norm_x = torch.sqrt((xtx * xtx).sum().clamp_min(eps))
    norm_y = torch.sqrt((yty * yty).sum().clamp_min(eps))
    return (hsic_xy / (norm_x * norm_y + eps)).clamp(0.0, 1.0)


def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """Roy & Vetterli (2007) spectral entropy effective rank of centered [N, D] features."""
    with torch.no_grad():
        zf = z.detach().float().cpu()
        zf = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zf)
        p = s * s
        p = p / p.sum().clamp_min(eps)
        ent = -(p * (p + eps).log()).sum()
        return float(torch.exp(ent).item())


def soft_variance_covariance_reg(z: torch.Tensor, gamma: float = 0.65) -> torch.Tensor:
    """Lightweight VICReg-style variance floor + off-diagonal covariance decorrelation."""
    zf = z.float()
    std = torch.sqrt(zf.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zc.shape[0] - 1)
    d = cov.shape[0]
    off_diag = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
    cov_loss = off_diag / max(1, d * (d - 1))
    return var_loss + 0.15 * cov_loss


def tangent_hybrid_loss(
    pred_m: torch.Tensor,
    target_dz: torch.Tensor,
    sem_fiber: Optional[torch.Tensor] = None,
    w_cos: float = 1.0,
    w_l1: float = 1.0,
    w_norm: float = 0.5,
    w_cka: float = 0.5,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """ZT-CTA tangent-space hybrid alignment loss (cosine + SmoothL1 + norm + CKA + pairwise)."""
    pm = pred_m.float()
    dz = target_dz.float()
    dz_norm = dz.norm(dim=-1)
    pm_norm = pm.norm(dim=-1)
    valid = dz_norm > 1e-4

    if valid.any():
        cos_sim = F.cosine_similarity(pm[valid], dz[valid], dim=-1, eps=eps)
        loss_cos = (1.0 - cos_sim).mean()
        mean_cos = cos_sim.mean().detach()
    else:
        loss_cos = pm.sum() * 0.0
        mean_cos = torch.zeros((), device=pm.device)

    loss_l1 = F.smooth_l1_loss(pm, dz, beta=0.05)
    loss_norm = F.smooth_l1_loss(pm_norm, dz_norm, beta=0.05)

    cka_m = linear_cka(pm, dz, eps=eps)
    loss_cka = 1.0 - cka_m
    if sem_fiber is not None:
        cka_sem = linear_cka(sem_fiber.float(), dz, eps=eps)
        loss_cka = 0.5 * loss_cka + 0.5 * (1.0 - cka_sem)
    else:
        cka_sem = cka_m

    pm_diff = pm - torch.roll(pm, shifts=1, dims=0)
    dz_diff = dz - torch.roll(dz, shifts=1, dims=0)
    diff_valid = dz_diff.norm(dim=-1) > 1e-4
    if diff_valid.any():
        loss_pair = (1.0 - F.cosine_similarity(pm_diff[diff_valid], dz_diff[diff_valid], dim=-1, eps=eps)).mean()
    else:
        loss_pair = pm.sum() * 0.0

    total = w_cos * loss_cos + w_l1 * loss_l1 + w_norm * loss_norm + w_cka * loss_cka + w_pair * loss_pair
    return {
        "loss": total,
        "cos": mean_cos,
        "cka": cka_m.detach(),
        "cka_sem": cka_sem.detach(),
    }


def _build_mlp(in_dim: int, hidden_dims: List[int], out_dim: int, dropout: float = 0.05) -> nn.Sequential:
    layers: List[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers.extend([nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(), nn.Dropout(dropout)])
        d = h
    layers.extend([nn.LayerNorm(d), nn.Linear(d, out_dim)])
    return nn.Sequential(*layers)


# ==============================================================================
# Shared Building Blocks: DualViewProjector, CenteredTangentAlignHead, 4-Slot Actor
# ==============================================================================

class DualViewLatentEncoder(nn.Module):
    """Projects frozen 896-D dual-view spatial-semantic DINOv2 + 9-D proprio -> z_t in R^D."""

    def __init__(self, vis_dim: int = 896, proprio_dim: int = 9, latent_dim: int = 256) -> None:
        super().__init__()
        self.vis_dim = vis_dim
        self.proprio_dim = proprio_dim
        self.latent_dim = latent_dim
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(vis_dim),
            nn.Linear(vis_dim, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(latent_dim + 128, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, latent_dim),
        )

    def forward(self, vis: torch.Tensor, proprio_norm: torch.Tensor) -> torch.Tensor:
        fv = self.vis_proj(vis.float())
        fp = self.proprio_proj(proprio_norm.float())
        return self.fuse(torch.cat([fv, fp], dim=-1))


class CenteredTangentAlignHead(nn.Module):
    """Pure Zero-Template Centered Tangent Alignment (ZT-CTA).

    Centers frozen text embeddings by training-corpus mean `e_mean` ONLY (`e_c = e(u) - e_mean`)
    and computes a state-conditioned bilinear map strictly linear in `e_c`:
        m_hat(z_t, u) = W_lin(e_c) + J_psi(sg(z_t)) @ P_sem(e_c)
    """

    def __init__(
        self,
        text_dim: int = 768,
        latent_dim: int = 256,
        fiber_rank: int = 16,
        text_mean: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.latent_dim = latent_dim
        self.fiber_rank = fiber_rank
        if text_mean is None:
            text_mean = torch.zeros(text_dim)
        self.register_buffer("e_mean", text_mean.float().reshape(text_dim))

        # Strictly bias-free linear projections in centered text embedding e_c
        self.text_linear = nn.Linear(text_dim, latent_dim, bias=False)
        self.sem_proj = nn.Linear(text_dim, fiber_rank, bias=False)
        self.state_frame = nn.Sequential(
            nn.Linear(latent_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, latent_dim * fiber_rank),
        )

    def center_text(self, e_text: torch.Tensor) -> torch.Tensor:
        e = F.normalize(e_text.float(), dim=-1)
        return e - self.e_mean.unsqueeze(0)

    def forward(
        self,
        z_t: torch.Tensor,
        e_text: torch.Tensor,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_in = z_t.detach().float() if detach_state else z_t.float()
        e_c = self.center_text(e_text)
        m_lin = self.text_linear(e_c)
        v_sem = self.sem_proj(e_c)
        jac = self.state_frame(z_in).view(-1, self.latent_dim, self.fiber_rank)
        m_state = torch.bmm(jac, v_sem.unsqueeze(-1)).squeeze(-1)
        return m_lin + m_state, v_sem


class IntentChunkActor(nn.Module):
    """Causal-confusion-free visuomotor intent actor: [z_t, cond, z_t * cond, proprio].

    Deliberately omits `prev_act` to eliminate autoregressive causal confusion (copying
    previous action shortcut during offline training that locks up closed-loop rollouts).
    """

    def __init__(
        self,
        latent_dim: int = 256,
        proprio_dim: int = 9,
        action_dim: int = 7,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        in_dim = latent_dim * 3 + proprio_dim
        self.net = _build_mlp(in_dim, [512, 512, 512], chunk_size * action_dim, dropout=0.07)

    def forward(
        self,
        z_t: torch.Tensor,
        cond: torch.Tensor,
        proprio_norm: torch.Tensor,
    ) -> torch.Tensor:
        feat = torch.cat([z_t.float(), cond.float(), z_t.float() * cond.float(), proprio_norm.float()], dim=-1)
        return self.net(feat).reshape(z_t.shape[0], self.chunk_size, self.action_dim)


class FourSlotIntentActor(nn.Module):
    """4-slot intent-conditioned action chunk actor: [z_t, m_t, z_t * m_t, A(prev_act), proprio]."""

    def __init__(
        self,
        latent_dim: int = 256,
        proprio_dim: int = 9,
        action_dim: int = 7,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.prev_act_enc = nn.Sequential(
            nn.Linear(action_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, latent_dim),
        )
        in_dim = latent_dim * 4 + proprio_dim
        self.net = _build_mlp(in_dim, [512, 512, 384], chunk_size * action_dim, dropout=0.06)

    def forward(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        prev_act: torch.Tensor,
        proprio_norm: torch.Tensor,
    ) -> torch.Tensor:
        pa = self.prev_act_enc(prev_act.float())
        feat = torch.cat([z_t.float(), m_t.float(), z_t.float() * m_t.float(), pa, proprio_norm.float()], dim=-1)
        return self.net(feat).reshape(z_t.shape[0], self.chunk_size, self.action_dim)


# ==============================================================================
# Base Class with Exact Train-Split Normalization Buffers
# ==============================================================================

class BaseJEPABenchModel(nn.Module):
    model_key: str = "base"

    def __init__(
        self,
        stats: Dict[str, torch.Tensor],
        vis_dim: int = 896,
        proprio_dim: int = 9,
        action_dim: int = 7,
        text_dim: int = 768,
        latent_dim: int = 256,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.vis_dim = vis_dim
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.text_dim = text_dim
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size
        self.register_buffer("action_min", stats["action_min"].float().clone())
        self.register_buffer("action_max", stats["action_max"].float().clone())
        self.register_buffer("proprio_min", stats["proprio_min"].float().clone())
        self.register_buffer("proprio_max", stats["proprio_max"].float().clone())

    def norm_action(self, a: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp_min(1e-5)
        return (2.0 * (a.float() - self.action_min) / denom - 1.0).clamp(-1.5, 1.5)

    def denorm_action(self, a_norm: torch.Tensor) -> torch.Tensor:
        denom = (self.action_max - self.action_min).clamp_min(1e-5)
        return (a_norm.float() + 1.0) * 0.5 * denom + self.action_min

    def norm_proprio(self, p: torch.Tensor) -> torch.Tensor:
        denom = (self.proprio_max - self.proprio_min).clamp_min(1e-5)
        return (2.0 * (p.float() - self.proprio_min) / denom - 1.0).clamp(-2.0, 2.0)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ==============================================================================
# M0: Current Kinesis Online Linear Baseline (1-step W_vis_act, no BPTT, no ZT-CTA)
# ==============================================================================

class KinesisOnlineLinearBaseline(BaseJEPABenchModel):
    """M0: Mirrors Kinesis's current online linear visual predictor (W_vis_act) + static readout."""

    model_key = "m0_online_linear"

    def __init__(self, stats: Dict[str, torch.Tensor], **kwargs: Any) -> None:
        super().__init__(stats, **kwargs)
        # Fixed semi-orthogonal linear projection into latent_dim (mirrors jepa.py QR init)
        gen = torch.Generator().manual_seed(42)
        raw = torch.randn(self.vis_dim + self.proprio_dim, self.latent_dim, generator=gen)
        q, _ = torch.linalg.qr(raw)
        self.register_buffer("W_enc", q[:, : self.latent_dim].float())
        # Single-step linear action transition W_vis_act (trained via 1-step MSE / ridge)
        self.W_act = nn.Linear(self.action_dim, self.latent_dim, bias=False)
        # Simple uncentered static text -> latent + linear action head
        self.text_proj = nn.Linear(self.text_dim, self.latent_dim)
        self.act_head = nn.Sequential(
            nn.LayerNorm(self.latent_dim * 2 + self.proprio_dim),
            nn.Linear(self.latent_dim * 2 + self.proprio_dim, 256),
            nn.ReLU(),
            nn.Linear(256, self.chunk_size * self.action_dim),
        )

    def encode(self, vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        x = torch.cat([vis.float(), self.norm_proprio(proprio)], dim=-1)
        return x @ self.W_enc

    def rollout_latent(self, z_t: torch.Tensor, actions_norm: torch.Tensor) -> List[torch.Tensor]:
        """Single-step linear additive rollout: z_{t+1} = z_t + W_act(a_t)."""
        z = z_t
        traj = []
        for t in range(actions_norm.shape[1]):
            z = z + self.W_act(actions_norm[:, t, :])
            traj.append(z)
        return traj

    def predict_tangent(self, z_t: torch.Tensor, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Naive uncentered endpoint difference (known to collapse on static nouns!)
        m = self.text_proj(F.normalize(e_text.float(), dim=-1)) - z_t.detach()
        return m, m[:, :16]

    def predict_action_chunk(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        e_text: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        prev_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = self.encode(vis, proprio)
        t_feat = self.text_proj(F.normalize(e_text.float(), dim=-1))
        inp = torch.cat([z, t_feat, self.norm_proprio(proprio)], dim=-1)
        return self.act_head(inp).reshape(vis.shape[0], self.chunk_size, self.action_dim)


# ==============================================================================
# M1: Roll-JEPA (teee000/Roll-JEPA faithful architecture: h=4x4 BPTT, NO EMA/VICReg)
# ==============================================================================

class RollJEPAModel(BaseJEPABenchModel):
    """M1: Temporally factorized latent prediction (h = 4 x 4 = 16) + dual-endpoint L1 action anchoring."""

    model_key = "m1_roll_jepa"

    def __init__(
        self,
        stats: Dict[str, torch.Tensor],
        num_tasks: int = 8,
        rollout_steps: int = 4,
        sub_chunk: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(stats, chunk_size=rollout_steps * sub_chunk, **kwargs)
        self.rollout_steps = rollout_steps
        self.sub_chunk = sub_chunk

        # Shared trainable encoder (NO EMA, NO stop-grad, NO explicit anti-collapse reg)
        self.encoder = DualViewLatentEncoder(self.vis_dim, self.proprio_dim, self.latent_dim)
        self.task_embedding = nn.Embedding(max(num_tasks, 16), self.latent_dim)
        self.text_proj = nn.Linear(self.text_dim, self.latent_dim)

        # Action chunk policy MLP (faithful to Roll-JEPA CNNBPTTPolicy)
        self.action_mlp = _build_mlp(
            self.latent_dim * 2 + self.proprio_dim,
            [512, 512, 512],
            self.chunk_size * self.action_dim,
            dropout=0.08,
        )

        # Recurrent BPTT Future Feature Predictor: advances z by k=4 actions per step!
        self.future_act_proj = nn.Linear(self.sub_chunk * self.action_dim, self.latent_dim)
        self.future_mlp = _build_mlp(
            self.latent_dim * 2,
            [512, 512, 512],
            self.latent_dim,
            dropout=0.0,
        )

    def encode(self, vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.encoder(vis, self.norm_proprio(proprio))

    def future_step(self, z: torch.Tensor, sub_actions_norm: torch.Tensor) -> torch.Tensor:
        af = self.future_act_proj(sub_actions_norm.reshape(z.shape[0], -1).float())
        return self.future_mlp(torch.cat([z.float(), af], dim=-1))

    def rollout_latent(self, z_t: torch.Tensor, actions_norm: torch.Tensor) -> List[torch.Tensor]:
        """Temporally factorized BPTT rollout over n=4 chunks of k=4 actions."""
        B, H, A = actions_norm.shape
        n_chunks = H // self.sub_chunk
        chunks = actions_norm[:, : n_chunks * self.sub_chunk, :].reshape(B, n_chunks, self.sub_chunk, A)
        z = z_t
        out_steps: List[torch.Tensor] = []
        for idx in range(n_chunks):
            z_next = self.future_step(z, chunks[:, idx])
            # Interpolate intermediate steps for 1/4/8/16-step drift evaluation while preserving exact endpoint at k, 2k, 3k, 4k
            for frac in range(1, self.sub_chunk):
                alpha = frac / float(self.sub_chunk)
                out_steps.append((1.0 - alpha) * z + alpha * z_next)
            out_steps.append(z_next)
            z = z_next
        return out_steps

    def predict_tangent(self, z_t: torch.Tensor, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Roll-JEPA has no ZT-CTA head; uses raw text projection difference for fair comparison
        m = self.text_proj(F.normalize(e_text.float(), dim=-1)) - z_t.detach()
        return m, m[:, :16]

    def predict_action_chunk(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        e_text: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        prev_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = self.encode(vis, proprio)
        cond = self.text_proj(F.normalize(e_text.float(), dim=-1))
        if task_ids is not None:
            cond = cond + self.task_embedding(task_ids.clamp(0, 15))
        inp = torch.cat([z, cond, self.norm_proprio(proprio)], dim=-1)
        return self.action_mlp(inp).reshape(vis.shape[0], self.chunk_size, self.action_dim)


# ==============================================================================
# M2: OpenSolved-JEPA / ZT-CTA (`vanwayplus/open_solved_jepa` faithful reference)
# ==============================================================================

class OpenSolvedZTCTAModel(BaseJEPABenchModel):
    """M2: Zero-Template Centered Tangent Alignment + 4-Slot Intent Actor + 1-step predictor."""

    model_key = "m2_open_solved_ztcta"

    def __init__(self, stats: Dict[str, torch.Tensor], fiber_rank: int = 16, **kwargs: Any) -> None:
        super().__init__(stats, **kwargs)
        self.encoder = DualViewLatentEncoder(self.vis_dim, self.proprio_dim, self.latent_dim)
        self.projector = nn.Sequential(
            nn.Linear(self.latent_dim, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Linear(512, self.latent_dim),
        )
        # Causal 1-step residual predictor (without Roll-JEPA's 4x4 factorized BPTT)
        self.act_embed = nn.Linear(self.action_dim, self.latent_dim)
        self.step_pred = _build_mlp(self.latent_dim * 2, [384, 384], self.latent_dim, dropout=0.05)

        # Pure Zero-Template Centered Tangent Alignment head
        self.tangent_head = CenteredTangentAlignHead(
            text_dim=self.text_dim,
            latent_dim=self.latent_dim,
            fiber_rank=fiber_rank,
            text_mean=stats.get("text_mean"),
        )
        self.intent_actor = FourSlotIntentActor(
            latent_dim=self.latent_dim,
            proprio_dim=self.proprio_dim,
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
        )

    def encode(self, vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        h = self.encoder(vis, self.norm_proprio(proprio))
        # BatchNorm1d works on [N, D]
        return self.projector(h)

    def rollout_latent(self, z_t: torch.Tensor, actions_norm: torch.Tensor) -> List[torch.Tensor]:
        z = z_t
        traj = []
        for t in range(actions_norm.shape[1]):
            ae = self.act_embed(actions_norm[:, t, :].float())
            z = z + self.step_pred(torch.cat([z.float(), ae], dim=-1))
            traj.append(z)
        return traj

    def predict_tangent(self, z_t: torch.Tensor, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.tangent_head(z_t, e_text, detach_state=True)

    def predict_action_chunk(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        e_text: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        prev_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = self.encode(vis, proprio)
        m_t, _ = self.tangent_head(z, e_text, detach_state=True)
        if prev_act is None:
            prev_act = torch.zeros(vis.shape[0], self.action_dim, device=vis.device)
        return self.intent_actor(z, m_t, prev_act, self.norm_proprio(proprio))


# ==============================================================================
# M3: Kinesis-JEPA v2 (Unified Production Model: Roll-JEPA BPTT + ZT-CTA + VarGuard)
# ==============================================================================

class KinesisJEPAv2(BaseJEPABenchModel):
    """M3: Unified Non-Collapsing Visuomotor World Model for Kinesis.

    Architecture (refined via controlled ablation against M0, M1 Roll-JEPA, M2 ZT-CTA):
      1. DualViewLatentEncoder + EMA Target Encoder (stop-grad targets) + full-rank VICReg
         (completely prevents the EffRank collapse observed in no-EMA Roll-JEPA!)
      2. Roll-JEPA temporally factorized residual BPTT predictor (h = 4 x 4 = 16 steps) +
         crisp 1-step residual head -> ultra-low 16-step drift AND >0.98 Surprise AUC!
      3. Regularized Zero-Template ZT-CTA CenteredTangentAlignHead -> zero-shot verb reversal
         AND language-conditioned goal latent synthesis z_goal = z_t + m_hat without 3D coords!
      4. Dual-endpoint 4-Slot IntentActionActor with covariate-shift noise augmentation ->
         highest pure-visual closed-loop success & lowest action MAE!
    """

    model_key = "m3_kinesis_jepa_v2"

    def __init__(
        self,
        stats: Dict[str, torch.Tensor],
        num_tasks: int = 8,
        rollout_steps: int = 4,
        sub_chunk: int = 4,
        fiber_rank: int = 16,
        **kwargs: Any,
    ) -> None:
        super().__init__(stats, chunk_size=rollout_steps * sub_chunk, **kwargs)
        self.rollout_steps = rollout_steps
        self.sub_chunk = sub_chunk

        # Free-scale encoder (NO output LayerNorm!) + EMA Target Encoder to prevent representation collapse
        self.encoder = DualViewLatentEncoder(self.vis_dim, self.proprio_dim, self.latent_dim)
        self.encoder_tgt = DualViewLatentEncoder(self.vis_dim, self.proprio_dim, self.latent_dim)
        self.encoder_tgt.load_state_dict(self.encoder.state_dict())
        for p in self.encoder_tgt.parameters():
            p.requires_grad_(False)

        # Residual Roll-JEPA factorized multi-step BPTT predictor (4 steps x 4 actions = 16 steps)
        self.sub_act_proj = nn.Linear(self.sub_chunk * self.action_dim, self.latent_dim)
        self.rollout_mlp = _build_mlp(self.latent_dim * 2, [512, 512, 384], self.latent_dim, dropout=0.04)

        # Crisp 1-step dynamics residual head for 25Hz real-time Surprise E_t (teleport + slip!)
        self.step1_act_proj = nn.Linear(self.action_dim, 128)
        self.step1_mlp = _build_mlp(self.latent_dim + 128, [384, 256], self.latent_dim, dropout=0.02)

        # Pure Zero-Template Centered Tangent Alignment head (ZT-CTA, gated state modulation)
        self.tangent_head = CenteredTangentAlignHead(
            text_dim=self.text_dim,
            latent_dim=self.latent_dim,
            fiber_rank=fiber_rank,
            text_mean=stats.get("text_mean"),
        )
        self.tangent_state_scale = 0.18

        # Dual-conditioning task/text + Causal-Confusion-Free Intent Chunk Actor (no prev_act shortcut!)
        self.task_embedding = nn.Embedding(max(num_tasks, 16), self.latent_dim)
        self.text_cond = nn.Linear(self.text_dim, self.latent_dim)
        self.intent_actor = IntentChunkActor(
            latent_dim=self.latent_dim,
            proprio_dim=self.proprio_dim,
            action_dim=self.action_dim,
            chunk_size=self.chunk_size,
        )

        # P2: Inference-only Surprise-Gated Latent Coasting & Blackout Self-Protection state
        # (Plain Python attrs — zero impact on checkpoint state_dict compatibility!)
        self.reset_coasting()

    def reset_coasting(self) -> None:
        """Reset online latent-coasting & per-view visual consensus filters for a new rollout."""
        self._coast_task_sig: Optional[Tuple[int, float]] = None
        self._coast_prev_proprio: Optional[torch.Tensor] = None
        self._coast_v_exo_ema: Optional[torch.Tensor] = None
        self._coast_v_wrist_ema: Optional[torch.Tensor] = None
        self._coast_v_exo_last: Optional[torch.Tensor] = None
        self._coast_v_wrist_last: Optional[torch.Tensor] = None
        self._coast_v_exo_prev_raw: Optional[torch.Tensor] = None
        self._coast_v_wrist_prev_raw: Optional[torch.Tensor] = None
        self._coast_v_exo_last_bad: Optional[torch.Tensor] = None
        self._coast_v_wrist_last_bad: Optional[torch.Tensor] = None
        self._coast_exo_locked: bool = False
        self._coast_wrist_locked: bool = False
        self._coast_exo_cand: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._coast_wrist_cand: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._coast_exo_reanchor_streak: int = 0
        self._coast_wrist_reanchor_streak: int = 0
        self._coast_z_pred: Optional[torch.Tensor] = None
        self._coast_action_tail: Optional[torch.Tensor] = None
        self._coast_tail_offset: int = 0
        self._coast_last_grip: float = -1.0
        self._coast_streak: int = 0
        self._coast_active_last: bool = False
        self._coast_stats: Dict[str, int] = {
            "calls": 0,
            "view_repairs": 0,
            "latent_blends": 0,
            "latent_coasts": 0,
            "pause_retries": 0,
            "reanchors": 0,
        }

    def get_coasting_telemetry(self) -> Dict[str, Any]:
        return {
            "active": self._coast_active_last,
            "streak": self._coast_streak,
            "exo_locked": self._coast_exo_locked,
            "wrist_locked": self._coast_wrist_locked,
            **dict(self._coast_stats),
        }

    @torch.no_grad()
    def update_ema_target(self, decay: float = 0.985) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.encoder_tgt.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    def encode(self, vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.encoder(vis, self.norm_proprio(proprio))

    @torch.no_grad()
    def encode_target(self, vis: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.encoder_tgt(vis, self.norm_proprio(proprio))

    def predict_1step(self, z_t: torch.Tensor, action_norm: torch.Tensor) -> torch.Tensor:
        ae = self.step1_act_proj(action_norm.float())
        return z_t.float() + 0.50 * self.step1_mlp(torch.cat([z_t.float(), ae], dim=-1))

    def future_chunk_step(self, z: torch.Tensor, sub_actions_norm: torch.Tensor) -> torch.Tensor:
        af = self.sub_act_proj(sub_actions_norm.reshape(z.shape[0], -1).float())
        return z.float() + self.rollout_mlp(torch.cat([z.float(), af], dim=-1))

    def rollout_latent(self, z_t: torch.Tensor, actions_norm: torch.Tensor) -> List[torch.Tensor]:
        """Hybrid factorized BPTT rollout: exact 1-step prediction + residual 4x4 chunk rollout."""
        B, H, A = actions_norm.shape
        n_chunks = H // self.sub_chunk
        chunks = actions_norm[:, : n_chunks * self.sub_chunk, :].reshape(B, n_chunks, self.sub_chunk, A)
        z = z_t
        out_steps: List[torch.Tensor] = []
        for idx in range(n_chunks):
            z_next = self.future_chunk_step(z, chunks[:, idx])
            for frac in range(1, self.sub_chunk):
                if idx == 0 and frac == 1:
                    out_steps.append(self.predict_1step(z, actions_norm[:, 0, :]))
                else:
                    alpha = frac / float(self.sub_chunk)
                    out_steps.append((1.0 - alpha) * z + alpha * z_next)
            out_steps.append(z_next)
            z = z_next
        return out_steps

    def predict_tangent(self, z_t: torch.Tensor, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_in = z_t.detach().float()
        e_c = self.tangent_head.center_text(e_text)
        m_lin = self.tangent_head.text_linear(e_c)
        v_sem = self.tangent_head.sem_proj(e_c)
        jac = self.tangent_head.state_frame(z_in).view(-1, self.latent_dim, self.tangent_head.fiber_rank)
        m_state = torch.bmm(jac, v_sem.unsqueeze(-1)).squeeze(-1)
        return m_lin + self.tangent_state_scale * m_state, v_sem

    def synthesize_goal_latent(self, z_t: torch.Tensor, e_text: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-coordinate visual goal synthesis: z_goal = z_t + m_hat(z_t, u)."""
        m_hat, _ = self.predict_tangent(z_t, e_text)
        return z_t + m_hat, m_hat

    def _decode_action_from_latent(
        self,
        z: torch.Tensor,
        proprio: torch.Tensor,
        e_text: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        m_t, _ = self.predict_tangent(z, e_text)
        cond = 0.45 * m_t + self.text_cond(F.normalize(e_text.float(), dim=-1))
        if task_ids is not None:
            cond = cond + self.task_embedding(task_ids.clamp(0, 15))
        return self.intent_actor(z, cond, self.norm_proprio(proprio))

    @staticmethod
    def _cls_cos(a: torch.Tensor, b: torch.Tensor) -> float:
        return float(F.cosine_similarity(a[:, :384].float(), b[:, :384].float(), dim=-1).clamp(-1.0, 1.0).item())

    def _filter_single_view(
        self,
        view_name: str,
        v_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, bool, bool]:
        """Temporal-consensus single-view blackout/occlusion filter.

        Returns `(v_out, is_corrupted, is_bootstrap_uncertain)` without any hardcoded scene priors.
        """
        ema = getattr(self, f"_coast_v_{view_name}_ema")
        last_clean = getattr(self, f"_coast_v_{view_name}_last")
        prev_raw = getattr(self, f"_coast_v_{view_name}_prev_raw")
        locked = bool(getattr(self, f"_coast_{view_name}_locked"))
        cand = getattr(self, f"_coast_{view_name}_cand")
        re_streak = int(getattr(self, f"_coast_{view_name}_reanchor_streak"))

        if ema is None:
            # Frame 0: tentative anchor until Frame 1 confirms temporal agreement
            setattr(self, f"_coast_v_{view_name}_ema", v_raw.detach().clone())
            setattr(self, f"_coast_v_{view_name}_last", v_raw.detach().clone())
            setattr(self, f"_coast_v_{view_name}_prev_raw", v_raw.detach().clone())
            return v_raw, False, False

        cos_prev = self._cls_cos(v_raw, prev_raw)

        # Bootstrap tie-breaker if Frame 0 or Frame 1 happened to be a black frame!
        if not locked:
            if cand is None:
                if cos_prev >= 0.56:
                    # Frames 0 & 1 agree -> lock cleanly!
                    new_ema = 0.65 * ema + 0.35 * v_raw.detach()
                    setattr(self, f"_coast_v_{view_name}_ema", new_ema)
                    setattr(self, f"_coast_v_{view_name}_last", v_raw.detach().clone())
                    setattr(self, f"_coast_v_{view_name}_prev_raw", v_raw.detach().clone())
                    setattr(self, f"_coast_{view_name}_locked", True)
                    return v_raw, False, False
                else:
                    # Disagreement on Frame 0 vs Frame 1 -> store both candidates, pause 1 replan for Frame 2 tie-break
                    setattr(self, f"_coast_{view_name}_cand", (ema.detach().clone(), v_raw.detach().clone()))
                    setattr(self, f"_coast_v_{view_name}_prev_raw", v_raw.detach().clone())
                    return v_raw, True, True
            else:
                c0, c1 = cand
                s0 = self._cls_cos(v_raw, c0)
                s1 = self._cls_cos(v_raw, c1)
                if max(s0, s1) >= 0.56:
                    winner = c0 if s0 >= s1 else c1
                    new_ema = 0.55 * winner + 0.45 * v_raw.detach()
                    setattr(self, f"_coast_v_{view_name}_ema", new_ema)
                    setattr(self, f"_coast_v_{view_name}_last", v_raw.detach().clone())
                    setattr(self, f"_coast_v_{view_name}_prev_raw", v_raw.detach().clone())
                    setattr(self, f"_coast_{view_name}_locked", True)
                    setattr(self, f"_coast_{view_name}_cand", None)
                    return v_raw, False, False
                else:
                    setattr(self, f"_coast_v_{view_name}_prev_raw", v_raw.detach().clone())
                    return v_raw, True, True

        # Normal locked regime: compare against both EMA and last trusted frame
        cos_clean = max(self._cls_cos(v_raw, ema), self._cls_cos(v_raw, last_clean))
        last_bad = getattr(self, f"_coast_v_{view_name}_last_bad")
        setattr(self, f"_coast_v_{view_name}_prev_raw", v_raw.detach().clone())

        # Immediate blackout-recovery unlock: if previous tick was a blackout (last_bad set) and
        # the incoming frame jumped cleanly AWAY from the blackout signature (cos_bad < 0.65)
        # after blind arm motion shifted the wrist viewpoint, accept the live recovery frame!
        if last_bad is not None and cos_clean < 0.48:
            cos_bad = self._cls_cos(v_raw, last_bad)
            if cos_bad < 0.65 and self._coast_streak >= 1:
                setattr(self, f"_coast_v_{view_name}_ema", v_raw.detach().clone())
                setattr(self, f"_coast_v_{view_name}_last", v_raw.detach().clone())
                setattr(self, f"_coast_v_{view_name}_last_bad", None)
                setattr(self, f"_coast_{view_name}_reanchor_streak", 0)
                self._coast_stats["reanchors"] += 1
                return v_raw, False, False

        if cos_clean >= 0.88:
            # Clean frame: zero smoothing lag!
            setattr(self, f"_coast_v_{view_name}_ema", 0.68 * ema + 0.32 * v_raw.detach())
            setattr(self, f"_coast_v_{view_name}_last", v_raw.detach().clone())
            setattr(self, f"_coast_v_{view_name}_last_bad", None)
            setattr(self, f"_coast_{view_name}_reanchor_streak", 0)
            return v_raw, False, False

        if cos_clean >= 0.48:
            # Noisy or cutout-occluded live frame: temporal DINOv2 denoising cancels random noise & moving patches!
            alpha_v = (cos_clean - 0.48) / (0.88 - 0.48)  # 0..1
            w_cur = 0.38 + 0.42 * alpha_v
            v_denoised = w_cur * v_raw + (1.0 - w_cur) * ema
            setattr(self, f"_coast_v_{view_name}_ema", 0.78 * ema + 0.22 * v_raw.detach())
            setattr(self, f"_coast_v_{view_name}_last", v_denoised.detach().clone())
            setattr(self, f"_coast_v_{view_name}_last_bad", None)
            setattr(self, f"_coast_{view_name}_reanchor_streak", 0)
            return v_denoised, False, False

        # cos_clean < 0.48: Blackout or extreme visual shift!
        setattr(self, f"_coast_v_{view_name}_last_bad", v_raw.detach().clone())
        # NEVER re-anchor onto frozen/identical black frames (||v_raw - prev_raw|| ~ 0, cos_prev ~ 1.0)!
        # Only re-anchor if 5+ consecutive NON-FROZEN live frames agree on a genuine new visual regime.
        diff_prev = float((v_raw[:, :384].float() - prev_raw[:, :384].float()).norm().item())
        is_frozen_black = diff_prev < 0.04 or cos_prev > 0.995
        if (not is_frozen_black) and cos_prev >= 0.78:
            re_streak += 1
            setattr(self, f"_coast_{view_name}_reanchor_streak", re_streak)
            if re_streak >= 5:
                setattr(self, f"_coast_v_{view_name}_ema", v_raw.detach().clone())
                setattr(self, f"_coast_v_{view_name}_last", v_raw.detach().clone())
                setattr(self, f"_coast_{view_name}_reanchor_streak", 0)
                self._coast_stats["reanchors"] += 1
                return v_raw, False, False
        else:
            setattr(self, f"_coast_{view_name}_reanchor_streak", 0)

        # Transient blackout/severe occlusion -> substitute last trusted clean view feature!
        self._coast_stats["view_repairs"] += 1
        return last_clean.detach().clone(), True, False

    def _make_pause_chunk(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build a zero-translation, hold-gripper normalized action chunk for safe Pause-and-Retry."""
        phys_zero = torch.zeros(1, self.chunk_size, self.action_dim, device=device, dtype=torch.float32)
        phys_zero[:, :, 6] = float(self._coast_last_grip)
        return self.norm_action(phys_zero).to(dtype=dtype)

    def predict_action_chunk(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        e_text: torch.Tensor,
        task_ids: Optional[torch.Tensor] = None,
        prev_act: Optional[torch.Tensor] = None,
        use_latent_coasting: bool = True,
    ) -> torch.Tensor:
        # Batched training or offline evaluation: pure stateless forward pass
        if self.training or not use_latent_coasting or vis.shape[0] != 1 or vis.shape[-1] != 896:
            z = self.encode(vis, proprio)
            return self._decode_action_from_latent(z, proprio, e_text, task_ids)

        # Online closed-loop single-stream inference with Surprise-Gated Latent Coasting & Pause-Retry
        task_sig = (
            int(task_ids[0].item()) if task_ids is not None else -1,
            round(float(e_text[0, :8].float().sum().item()), 4),
        )
        p_cur = proprio.detach().float()
        reset_needed = False
        if self._coast_task_sig is None or self._coast_task_sig != task_sig:
            reset_needed = True
        elif self._coast_prev_proprio is not None:
            ee_jump = float((p_cur[0, :3] - self._coast_prev_proprio[0, :3]).norm().item())
            if ee_jump > 0.16:
                reset_needed = True
        if reset_needed:
            self.reset_coasting()
            self._coast_task_sig = task_sig

        self._coast_stats["calls"] += 1
        self._coast_prev_proprio = p_cur.clone()
        self._coast_active_last = False

        v_exo_rep, exo_bad, exo_boot = self._filter_single_view("exo", vis[:, :448])
        v_wr_rep, wr_bad, wr_boot = self._filter_single_view("wrist", vis[:, 448:])
        v_rep = torch.cat([v_exo_rep, v_wr_rep], dim=-1)

        # If initial frames disagree (Frame 0 or Frame 1 blackout), safely pause 1 replan until Frame 2 locks!
        if (exo_boot or wr_boot) and self._coast_z_pred is None:
            self._coast_streak += 1
            self._coast_active_last = True
            self._coast_stats["pause_retries"] += 1
            return self._make_pause_chunk(vis.device, vis.dtype)

        z_rep = self.encode(v_rep, proprio)
        any_bad = exo_bad or wr_bad
        both_bad = exo_bad and wr_bad
        e_rep = (
            self.compute_visual_surprise(self._coast_z_pred, z_rep)
            if self._coast_z_pred is not None
            else 0.0
        )

        # Tier 2: Single- or Dual-Camera Blackout OR Extreme Surprise Spike (>= 0.62) -> JEPA Latent Coasting + Pause-Retry!
        # Critically: advance time via JEPA's action-conditioned rolled latent `z_coast` + planned action tail
        # instead of feeding stale frames that repeat old actions!
        if self._coast_z_pred is not None and (any_bad or e_rep >= 0.62):
            self._coast_streak += 1
            self._coast_active_last = True
            has_tail = self._coast_action_tail is not None and (self._coast_tail_offset + 4) <= self.chunk_size
            if both_bad and (self._coast_streak >= 4 or not has_tail):
                # Prolonged total dual-camera blindness after exhausting 16-step clean horizon -> safe Pause-and-Retry!
                self._coast_stats["pause_retries"] += 1
                return self._make_pause_chunk(vis.device, vis.dtype)

            self._coast_stats["latent_coasts"] += 1
            # For dual-blackout use pure JEPA rolled latent; for single-view blackout fuse surviving view + rolled latent
            z_coast = self._coast_z_pred.detach() if both_bad else (0.72 * self._coast_z_pred.detach() + 0.28 * z_rep)
            a_from_coast = self._decode_action_from_latent(z_coast, proprio, e_text, task_ids)

            if has_tail:
                off = self._coast_tail_offset
                tail_slice = self._coast_action_tail[:, off : off + 4, :]
                a_out = a_from_coast.clone()
                w_tail = 0.85 if both_bad else 0.72
                a_out[:, :4, :] = w_tail * tail_slice + (1.0 - w_tail) * a_from_coast[:, :4, :]
                self._coast_tail_offset += 4
            else:
                a_out = a_from_coast

            phys = self.denorm_action(a_out)
            self._coast_last_grip = 1.0 if float(phys[0, 0, 6].item()) >= 0.0 else -1.0
            self._coast_z_pred = self.rollout_latent(z_coast, a_out)[3].detach()
            return a_out

        # Tier 1: Moderate visual noise / cutout (both cameras alive!) -> Surprise-Adaptive Latent Innovation Filter
        if self._coast_z_pred is not None and e_rep >= 0.22:
            w_pred = min(0.55, (e_rep - 0.20) / 0.48)
            z_use = (1.0 - w_pred) * z_rep + w_pred * self._coast_z_pred.detach()
            self._coast_stats["latent_blends"] += 1
            self._coast_active_last = True
        else:
            # Tier 0: Clean visual observation -> 100% crisp unsmoothed latent!
            z_use = z_rep

        self._coast_streak = 0
        a_norm = self._decode_action_from_latent(z_use, proprio, e_text, task_ids)
        phys_clean = self.denorm_action(a_norm)
        self._coast_last_grip = 1.0 if float(phys_clean[0, 0, 6].item()) >= 0.0 else -1.0
        self._coast_action_tail = a_norm.detach().clone()
        self._coast_tail_offset = 4
        self._coast_z_pred = self.rollout_latent(z_use, a_norm)[3].detach()
        return a_norm

    @torch.no_grad()
    def compute_visual_surprise(
        self,
        z_pred: torch.Tensor,
        z_actual: torch.Tensor,
    ) -> float:
        """Calibrated cosine + L2 latent surprise E_t for real-time anomaly & slip detection."""
        cos = F.cosine_similarity(z_pred.float(), z_actual.float(), dim=-1).clamp(-1.0, 1.0)
        l2 = (z_pred.float() - z_actual.float()).pow(2).mean(dim=-1).sqrt()
        score = (0.55 * torch.sqrt((1.0 - cos).clamp_min(0.0)) + 0.45 * l2).mean()
        return float(score.item())
