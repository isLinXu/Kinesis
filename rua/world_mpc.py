"""Local visual-model linearization for simulation-only final CEM reranking."""

from dataclasses import dataclass
import time

import numpy as np


@dataclass(frozen=True)
class WorldHint:
    at: float
    origin: tuple
    action_basis: np.ndarray
    goal_basis: np.ndarray
    model: str
    dt: float


def linearize(model, visual, proprio, latent, sample, dt):
    """Probe four-step action and goal sensitivities outside the control loop."""
    import torch

    with torch.no_grad():
        # Each row excites one axis at one time step, with +/- 1 cm displacements.
        basis = torch.eye(12, device=latent.device).reshape(12, 4, 3)
        actions = torch.zeros(24, 4, 7, device=latent.device)
        actions[:, :, :3] = torch.cat([basis, -basis]) * .2
        kwargs = {}
        if model.model_key == "kinesis_jepa_v3":
            kwargs["dt"] = torch.full((24,), dt, device=latent.device)
        z4 = model.rollout_latent(latent.expand(24, -1), model.norm_action(actions), **kwargs)[3]
        xyz = torch.eye(3, device=latent.device)
        goals = proprio.repeat(6, 1)
        goals[:, :3] += torch.cat([xyz, -xyz]) * .01
        zg = model.encode(visual.expand(6, -1), goals)
        ja = (z4[:12] - z4[12:]) / .02
        jg = (zg[:3] - zg[3:]) / .02
        return WorldHint(sample.at, sample.proprio[:3], ja.cpu().numpy(), jg.cpu().numpy(),
                         model.model_key, dt)


def rerank(hint, samples, costs, collision, boundary, current, goal, dt, weight, top_k):
    """Only near-ties without predicted penalties are eligible for a bounded bonus."""
    status = {"applied": False, "changed": False}
    if hint is None or samples.shape[1] < 4 or not 0 < weight <= 1:
        return costs, status
    age = time.monotonic() - hint.at
    if not 0 <= age <= .25 or abs(dt - hint.dt) > .001 or np.linalg.norm(current - hint.origin) > .04:
        return costs, status
    best = int(costs.argmin())
    if collision[best] > 0 or boundary[best] > 0 or np.linalg.norm(goal-current) < .018:
        return costs, status
    ids = costs.argsort()[:top_k]
    budget = costs[best] * .03
    ids = ids[(collision[ids] == 0) & (boundary[ids] == 0) & (costs[ids] <= costs[best] + budget)]
    if len(ids) < 2:
        return costs, status
    xyz = samples[ids, :4, :3].copy()
    xyz *= np.minimum(1., .52 * dt / np.maximum(np.linalg.norm(xyz, axis=2, keepdims=True), 1e-9))
    effect = xyz.reshape(len(ids), 12) @ hint.action_basis
    target = (goal - current) @ hint.goal_basis
    norms = np.linalg.norm(effect, axis=1) * np.linalg.norm(target)
    if not np.all(np.isfinite(norms)) or np.min(norms) < 1e-9:
        return costs, status
    alignment = np.clip(effect @ target / norms, -1, 1)
    if not np.isfinite(alignment).all() or np.ptp(alignment) < .005:
        return costs, status
    adjusted = costs.copy()
    adjusted[ids] -= weight * budget * (alignment - alignment.min()) / np.ptp(alignment)
    winner = int(adjusted.argmin())
    # Preserve the baseline planner's ability to detour, but never introduce
    # a retreat when its first command would already approach the target.
    if winner != best:
        first = samples[[best, winner], 0, :3].copy()
        first *= np.minimum(1., .52 * dt / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-9))
        remaining = np.linalg.norm(goal - current - first, axis=1)
        if remaining[0] < np.linalg.norm(goal - current) <= remaining[1]:
            status.update(applied=True, veto="retreat", model=hint.model,
                          age_ms=round(1000*age, 2), candidates=len(ids))
            return costs, status
    status.update(applied=True, changed=winner != best, model=hint.model,
                  age_ms=round(1000*age, 2), candidates=len(ids),
                  base_cost_delta=float(costs[winner] - costs[best]))
    return adjusted, status
