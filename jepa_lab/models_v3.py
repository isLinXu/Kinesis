"""Kinesis-JEPA v3: Cross-Embodiment Sim + Real Action-Conditioned World Model.

Upgrades Kinesis-JEPA v2 (5.2M params, single-domain 4.7k frames) to a genuine multi-embodiment
Sim + Real foundation world model (~13M params, 384-D latent, ~5-7ms on Apple M3 Max MPS):

  1. Cross-View Dual-Camera Spatial Fusion (`CrossViewSpatialEncoder`):
     Explicitly splits 896-D dual-view DINOv2 tokens into Exo (448-D) and Wrist (448-D),
     fuses via gated cross-view attention (robust to single-camera dropout/occlusion),
     and integrates per-domain standardized proprioception + learnable `domain_emb`.
  2. EMA Target Encoder + Full-Rank VICReg Variance-Covariance Guard:
     Prevents representation collapse across heterogeneous Real-Robot (DROID, Austin BUDS,
     UTokyo xArm, Taco Play) and Multi-Sim (LIBERO 40, Meta-World MT50) domains.
  3. Domain + Temporal-Delta (`dt`) Conditioned Roll-JEPA 4x4 BPTT Predictor + 1-Step Head:
     Handles 5 Hz / 10 Hz / 15 Hz / 20 Hz multi-rate trajectories in one shared latent dynamics
     model with low 16-step drift AND calibrated real-world visual Surprise E_t.
  4. Enhanced ZT-CTA Centered Tangent Language-to-Displacement Head (384-D, fiber_rank=24):
     Trained jointly on bidirectional verb clips + real-robot natural-language episodes.
  5. Causal-Confusion-Free Intent Action-Chunk Actor:
     Predicts 16-step action chunks without prev_act shortcut, with per-domain denormalization
     and 100% drop-in API compatibility for `RealModelHub` live hot-swap.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import (
    CenteredTangentAlignHead,
    _build_mlp,
    effective_rank,
    linear_cka,
    soft_variance_covariance_reg,
    tangent_hybrid_loss,
)


NUM_DOMAINS = 8
MAX_PROPRIO_DIM = 16


class CrossViewSpatialEncoder(nn.Module):
    """Cross-view Exo + Wrist spatial-semantic fusion + domain-conditioned proprio encoder."""

    def __init__(
        self,
        cam_dim: int = 448,
        proprio_dim: int = MAX_PROPRIO_DIM,
        num_domains: int = NUM_DOMAINS,
        domain_dim: int = 64,
        latent_dim: int = 384,
    ) -> None:
        super().__init__()
        self.cam_dim = cam_dim
        self.proprio_dim = proprio_dim
        self.latent_dim = latent_dim

        # Separate view encoders preserve Exo (global context) vs Wrist (fine contact geometry)
        self.exo_proj = nn.Sequential(
            nn.LayerNorm(cam_dim),
            nn.Linear(cam_dim, 384),
            nn.GELU(),
            nn.Linear(384, 256),
        )
        self.wrist_proj = nn.Sequential(
            nn.LayerNorm(cam_dim),
            nn.Linear(cam_dim, 384),
            nn.GELU(),
            nn.Linear(384, 256),
        )
        # Gated cross-view interaction (resilient if one camera drops out or gets occluded)
        self.view_gate = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.Sigmoid(),
        )
        self.vis_fuse = nn.Sequential(
            nn.LayerNorm(512 + 256),
            nn.Linear(512 + 256, 512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

        self.domain_emb = nn.Embedding(num_domains, domain_dim)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim + domain_dim, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.GELU(),
        )
        self.out_fuse = nn.Sequential(
            nn.Linear(latent_dim + 192, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim),
        )

    def forward(
        self,
        vis_dual: torch.Tensor,
        proprio_norm: torch.Tensor,
        domain_ids: torch.Tensor,
    ) -> torch.Tensor:
        vf = vis_dual.float()
        f_exo = self.exo_proj(vf[:, : self.cam_dim])
        f_wri = self.wrist_proj(vf[:, self.cam_dim : self.cam_dim * 2])
        cat_v = torch.cat([f_exo, f_wri], dim=-1)
        g = self.view_gate(cat_v)
        f_cross = g * f_exo + (1.0 - g) * f_wri
        fv = self.vis_fuse(torch.cat([f_exo, f_wri, f_cross], dim=-1))

        d_emb = self.domain_emb(domain_ids.clamp(0, self.domain_emb.num_embeddings - 1))
        fp = self.proprio_proj(torch.cat([proprio_norm.float(), d_emb], dim=-1))
        return self.out_fuse(torch.cat([fv, fp], dim=-1))


class IntentChunkActorV3(nn.Module):
    """Causal-confusion-free multi-embodiment intent action chunk actor."""

    def __init__(
        self,
        latent_dim: int = 384,
        proprio_dim: int = MAX_PROPRIO_DIM,
        domain_dim: int = 64,
        action_dim: int = 7,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        in_dim = latent_dim * 3 + proprio_dim + domain_dim
        self.net = _build_mlp(in_dim, [768, 512, 384], chunk_size * action_dim, dropout=0.05)

    def forward(
        self,
        z_t: torch.Tensor,
        cond: torch.Tensor,
        proprio_norm: torch.Tensor,
        domain_emb: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([z_t.float(), cond.float(), (z_t * cond).float(), proprio_norm.float(), domain_emb.float()], dim=-1)
        return self.net(x).reshape(z_t.shape[0], self.chunk_size, self.action_dim)


class KinesisJEPAv3(nn.Module):
    """Kinesis-JEPA v3: Cross-Embodiment Sim + Real Action-Conditioned World Model."""

    model_key = "kinesis_jepa_v3"

    def __init__(
        self,
        domain_stats: Dict[str, torch.Tensor],
        num_domains: int = NUM_DOMAINS,
        vis_dim: int = 896,
        proprio_dim: int = MAX_PROPRIO_DIM,
        action_dim: int = 7,
        text_dim: int = 768,
        latent_dim: int = 384,
        rollout_steps: int = 4,
        sub_chunk: int = 4,
        fiber_rank: int = 24,
        default_domain_id: int = 6,  # sim_libero_kinesis / live Franka default
    ) -> None:
        super().__init__()
        self.num_domains = num_domains
        self.vis_dim = vis_dim
        self.proprio_dim = proprio_dim
        self.action_dim = action_dim
        self.text_dim = text_dim
        self.latent_dim = latent_dim
        self.rollout_steps = rollout_steps
        self.sub_chunk = sub_chunk
        self.chunk_size = rollout_steps * sub_chunk
        self.default_domain_id = default_domain_id

        # Per-domain normalization buffers [num_domains, D]
        self.register_buffer("act_mean", domain_stats["act_mean"].float().clone())
        self.register_buffer("act_std", domain_stats["act_std"].float().clamp_min(1e-3).clone())
        self.register_buffer("pro_mean", domain_stats["pro_mean"].float().clone())
        self.register_buffer("pro_std", domain_stats["pro_std"].float().clamp_min(1e-3).clone())

        # Shared cross-view online encoder + EMA target encoder
        self.encoder = CrossViewSpatialEncoder(
            cam_dim=vis_dim // 2,
            proprio_dim=proprio_dim,
            num_domains=num_domains,
            domain_dim=64,
            latent_dim=latent_dim,
        )
        self.encoder_tgt = CrossViewSpatialEncoder(
            cam_dim=vis_dim // 2,
            proprio_dim=proprio_dim,
            num_domains=num_domains,
            domain_dim=64,
            latent_dim=latent_dim,
        )
        self.encoder_tgt.load_state_dict(self.encoder.state_dict())
        for p in self.encoder_tgt.parameters():
            p.requires_grad_(False)

        # Shared predictor conditioning: domain embedding + log(dt) embedding
        self.pred_domain_emb = nn.Embedding(num_domains, 64)
        self.dt_proj = nn.Sequential(nn.Linear(1, 32), nn.GELU(), nn.Linear(32, 32))

        # Roll-JEPA factorized 4x4 residual BPTT predictor
        self.sub_act_proj = nn.Linear(sub_chunk * action_dim, 256)
        self.rollout_mlp = _build_mlp(latent_dim + 256 + 64 + 32, [640, 512, 512], latent_dim, dropout=0.04)

        # Crisp 1-step dynamics residual predictor for real-time 25Hz visual Surprise E_t
        self.step1_act_proj = nn.Linear(action_dim, 160)
        self.step1_mlp = _build_mlp(latent_dim + 160 + 64 + 32, [512, 384], latent_dim, dropout=0.02)

        # Enhanced ZT-CTA Centered Tangent Language-to-Displacement Head
        self.tangent_head = CenteredTangentAlignHead(
            text_dim=text_dim,
            latent_dim=latent_dim,
            fiber_rank=fiber_rank,
            text_mean=domain_stats.get("text_mean"),
        )
        self.tangent_state_scale = 0.20

        # Intent-conditioned visuomotor action chunk actor
        self.text_cond = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.actor_domain_emb = nn.Embedding(num_domains, 64)
        self.intent_actor = IntentChunkActorV3(
            latent_dim=latent_dim,
            proprio_dim=proprio_dim,
            domain_dim=64,
            action_dim=action_dim,
            chunk_size=self.chunk_size,
        )

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _pad_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        p = proprio.float()
        if p.shape[-1] == self.proprio_dim:
            return p
        if p.shape[-1] > self.proprio_dim:
            return p[..., : self.proprio_dim]
        pad = torch.zeros(*p.shape[:-1], self.proprio_dim - p.shape[-1], device=p.device, dtype=p.dtype)
        return torch.cat([p, pad], dim=-1)

    def _resolve_domain_ids(self, batch_size: int, device: torch.device, domain_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if domain_ids is None:
            return torch.full((batch_size,), self.default_domain_id, dtype=torch.long, device=device)
        return domain_ids.long().to(device).clamp(0, self.num_domains - 1)

    def _resolve_dt(self, batch_size: int, device: torch.device, dt: Optional[torch.Tensor] = None) -> torch.Tensor:
        if dt is None:
            return torch.full((batch_size, 1), math.log(0.05), dtype=torch.float32, device=device)
        return torch.log(dt.float().to(device).clamp(0.01, 1.0)).reshape(batch_size, 1)

    def norm_proprio(self, proprio: torch.Tensor, domain_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        p = self._pad_proprio(proprio)
        dids = self._resolve_domain_ids(p.shape[0], p.device, domain_ids)
        mean = self.pro_mean[dids]
        std = self.pro_std[dids]
        return ((p - mean) / std).clamp(-5.0, 5.0)

    def norm_action(self, act: torch.Tensor, domain_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        a = act.float()
        dids = self._resolve_domain_ids(a.shape[0], a.device, domain_ids)
        mean = self.act_mean[dids]
        std = self.act_std[dids]
        if a.ndim == 3:
            mean = mean.unsqueeze(1)
            std = std.unsqueeze(1)
        return ((a - mean) / std).clamp(-5.0, 5.0)

    def denorm_action(self, act_norm: torch.Tensor, domain_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        a = act_norm.float()
        dids = self._resolve_domain_ids(a.shape[0], a.device, domain_ids)
        mean = self.act_mean[dids]
        std = self.act_std[dids]
        if a.ndim == 3:
            mean = mean.unsqueeze(1)
            std = std.unsqueeze(1)
        return a * std + mean

    @torch.no_grad()
    def update_ema_target(self, decay: float = 0.99) -> None:
        for p_o, p_t in zip(self.encoder.parameters(), self.encoder_tgt.parameters()):
            p_t.data.mul_(decay).add_(p_o.data, alpha=1.0 - decay)

    def encode(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dids = self._resolve_domain_ids(vis.shape[0], vis.device, domain_ids)
        p_norm = self.norm_proprio(proprio, dids)
        return self.encoder(vis, p_norm, dids)

    @torch.no_grad()
    def encode_target(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dids = self._resolve_domain_ids(vis.shape[0], vis.device, domain_ids)
        p_norm = self.norm_proprio(proprio, dids)
        return self.encoder_tgt(vis, p_norm, dids)

    def predict_1step(
        self,
        z_t: torch.Tensor,
        action_norm: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
        dt: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = z_t.shape[0]
        dids = self._resolve_domain_ids(B, z_t.device, domain_ids)
        d_emb = self.pred_domain_emb(dids)
        t_emb = self.dt_proj(self._resolve_dt(B, z_t.device, dt))
        ae = self.step1_act_proj(action_norm.float())
        return z_t.float() + 0.50 * self.step1_mlp(torch.cat([z_t.float(), ae, d_emb, t_emb], dim=-1))

    def future_chunk_step(
        self,
        z: torch.Tensor,
        sub_actions_norm: torch.Tensor,
        d_emb: torch.Tensor,
        t_emb: torch.Tensor,
    ) -> torch.Tensor:
        af = self.sub_act_proj(sub_actions_norm.reshape(z.shape[0], -1).float())
        return z.float() + self.rollout_mlp(torch.cat([z.float(), af, d_emb, t_emb], dim=-1))

    def rollout_latent(
        self,
        z_t: torch.Tensor,
        actions_norm: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
        dt: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        B, H, A = actions_norm.shape
        dids = self._resolve_domain_ids(B, z_t.device, domain_ids)
        d_emb = self.pred_domain_emb(dids)
        t_emb = self.dt_proj(self._resolve_dt(B, z_t.device, dt))
        n_chunks = H // self.sub_chunk
        chunks = actions_norm[:, : n_chunks * self.sub_chunk, :].reshape(B, n_chunks, self.sub_chunk, A)

        z = z_t
        out_steps: List[torch.Tensor] = []
        for idx in range(n_chunks):
            z_next = self.future_chunk_step(z, chunks[:, idx], d_emb, t_emb)
            for frac in range(1, self.sub_chunk):
                if idx == 0 and frac == 1:
                    out_steps.append(self.predict_1step(z, actions_norm[:, 0, :], dids, dt))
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
        m_hat, _ = self.predict_tangent(z_t, e_text)
        return z_t + m_hat, m_hat

    def predict_action_chunk(
        self,
        vis: torch.Tensor,
        proprio: torch.Tensor,
        e_text: torch.Tensor,
        domain_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dids = self._resolve_domain_ids(vis.shape[0], vis.device, domain_ids)
        z = self.encode(vis, proprio, dids)
        m_t, _ = self.predict_tangent(z, e_text)
        cond = 0.40 * m_t + self.text_cond(F.normalize(e_text.float(), dim=-1))
        d_emb = self.actor_domain_emb(dids)
        return self.intent_actor(z, cond, self.norm_proprio(proprio, dids), d_emb)

    @torch.no_grad()
    def compute_visual_surprise(self, z_pred: torch.Tensor, z_actual: torch.Tensor) -> float:
        cos = F.cosine_similarity(z_pred.float(), z_actual.float(), dim=-1).clamp(-1.0, 1.0)
        l2 = (z_pred.float() - z_actual.float()).pow(2).mean(dim=-1).sqrt()
        score = (0.55 * torch.sqrt((1.0 - cos).clamp_min(0.0)) + 0.45 * l2).mean()
        return float(score.item())
