"""Within-domain action discrimination and representation regularization for v3."""
import torch
import torch.nn.functional as F


def spread_loss(z, domains):
    """Remove between-domain offsets before measuring within-domain diversity."""
    terms = []
    for d in domains.unique():
        x = z[domains == d].float()
        if len(x) < 3:
            continue
        x = x - x.mean(0)
        floor = F.relu(.55 - (x.square().mean(0) + 1e-4).sqrt()).mean()
        # Squared Frobenius distance to an isotropic centered sample Gram matrix.
        # A full feature covariance cannot be full-rank for small domain batches.
        gram = x @ x.T
        gram = gram / gram.diag().mean().clamp_min(1e-5)
        n = len(x)
        ideal = (torch.eye(n, device=x.device) * n - 1) / (n - 1)
        terms.append(floor + .5 * (gram - ideal).square().mean())
    return torch.stack(terms).mean() if terms else z.sum() * 0


def alternative_indices(ids, actions):
    """Choose a distinct within-domain trajectory, ignoring true or near duplicates."""
    with torch.no_grad():
        dist = torch.cdist(actions.flatten(1), actions.flatten(1)) / (actions.shape[1]*7)**.5
        valid = (ids[:, None] == ids[None, :]) & (dist > .10)
        # Random rather than hardest-only selection avoids bias toward outliers.
        neg = torch.rand_like(dist).masked_fill(~valid, -1).argmax(1)
        return neg, valid.any(1)


def displacement_nce(z, target0, target, pos, neg, valid, temperature=.12):
    """Contrast predicted changes from the SAME start against an EMA target change."""
    change = (target - target0).detach()
    good = valid & (change.square().mean(-1) > 1e-6)
    scores = torch.stack([F.cosine_similarity(pred - z, change, dim=-1)
                          for pred in (pos, neg)], dim=-1) / temperature
    loss = -scores.log_softmax(-1)[:, 0]
    return (loss * good).sum() / good.sum().clamp_min(1)


def contrast_terms(model, z, batch, actions, positive, targets):
    ids, dt = batch["domain_id"], batch["dt"]
    with torch.no_grad():
        z0 = model.encode_target(batch["vis_t"], batch["pro_t"], ids)
    indices, valid = alternative_indices(ids, actions)
    wrong = actions[indices]
    negative = model.rollout_latent(z, wrong, ids, dt)
    losses = []
    for h in (1, 4, 16):
        distinct = (wrong[:, :h] - actions[:, :h]).square().mean((1, 2)) > .01
        losses.append(displacement_nce(z, z0, targets[h], positive[h-1],
                                       negative[h-1], valid & distinct))
    return torch.stack(losses).mean()
