"""Four-tick LIBERO control heads over the frozen JEPA v3 encoder and rollout."""
import torch
from torch import nn
import torch.nn.functional as F


def physical(p, future):
    """Endpoint targets in 5 cm units and aperture in 8 cm units."""
    width = (future[..., 7:8] - future[..., 8:9]).abs()
    return torch.cat([(future[..., :3]-p[..., :3]) / .05, width / .08], -1)


def features(z, p, text, step):
    phase = step.float().reshape(-1, 1) / 200
    angles = phase * phase.new_tensor([6., 12., 24., 48.])
    return torch.cat([z, p[:, :9].clamp(-5, 5)*3, F.normalize(text)*40,
                      phase*4, angles.cos()*3, angles.sin()*3], -1)


def block(n, k):
    return nn.Sequential(nn.Linear(n, 192), nn.LayerNorm(192), nn.SiLU(),
                         nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, k))


class ControlHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(384+9+768+9, 256), nn.LayerNorm(256), nn.SiLU())
        self.actor = block(256, 28)
        self.goal = block(256, 4)
        self.forward_model = block(256+28+384, 4)
        self.inverse = block(256+384, 28)

    def policy(self, h):
        raw = self.actor(h).reshape(-1, 4, 7)
        return torch.cat([raw[:, :, :6].clamp(-1, 1),
                          torch.where(raw[:, :, 6:] >= 0, 1., -1.)], -1)

    def predict(self, h, actions, dz):
        raw = self.forward_model(torch.cat([h, actions.flatten(1)*3, dz], 1))
        return torch.cat([raw[:, :3], raw[:, 3:].sigmoid()], 1)


def rollout_delta(base, z, a):
    ids = torch.full((len(a),), 4, dtype=torch.long, device=a.device)
    return base.rollout_latent(z, base.norm_action(a, ids), ids)[-1]-z


def action_loss(raw, a):
    raw = raw.view_as(a)
    motion = F.smooth_l1_loss(raw[..., :6], a[..., :6], beta=.1, reduction="none").mean(-1)
    close = F.binary_cross_entropy_with_logits(raw[..., 6], (a[..., 6]>0).float(), reduction="none")
    return (motion + .25*close).mean(1)


def candidates(action):
    """Keep the policy proposal and vary translation only, preserving gripper timing."""
    eye = torch.eye(3, device=action.device)
    offset = torch.cat([eye, -eye])[:, None] * .14
    xyz = action[:, :, :3]
    proposals = torch.cat([xyz, xyz*.72, xyz*1.25, xyz+offset])
    return torch.cat([proposals.clamp(-1, 1), action[:, :, 3:].expand(len(proposals), -1, -1)], -1)


def select(actions, predicted, goal):
    error = (predicted-goal).square()
    cost = error[:, :3].sum(1) + .4*error[:, 3]
    cost += .25*(actions[:, :, :3]-actions[:1, :, :3]).square().mean((1, 2))
    if not torch.isfinite(cost).all() or cost[0]-cost.min() < .002:
        return 0
    return int(cost.argmin())
