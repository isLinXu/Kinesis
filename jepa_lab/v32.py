"""Contact-aware DAgger policy and short-horizon ensemble MPC for LIBERO."""
import torch
from torch import nn
from .v31 import rollout_delta, candidates as translations


def mlp(n, k):
    return nn.Sequential(nn.Linear(n, 128), nn.LayerNorm(128), nn.SiLU(),
                         nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, k))


def rotation(p, end):
    """Relative rotation vector proxy 2*xyz(q_end * conjugate(q_start)) / 0.25."""
    a, b = p[:, 3:7], end[:, 3:7]
    v = a[:, 3:]*b[:, :3]-b[:, 3:]*a[:, :3]+torch.linalg.cross(a[:, :3], b[:, :3])
    return torch.where((a*b).sum(1, keepdim=True)<0, -v, v)*8


def context(h, touch, previous):
    return torch.cat([h, 3*touch, 3*previous], 1)


def dynamics_input(base, heads, h, z, actions, touch):
    dz = rollout_delta(base, z, actions)
    prior = heads.predict(h, actions, dz)
    return torch.cat([h, actions.flatten(1)*3, dz, prior*4, touch*3], 1), prior


def contact_prior(raw, touch):
    """Model changes relative to a persistent, imperfect tactile reading."""
    return torch.cat([raw[..., :7], raw[..., 7:] + (2*touch-1)*3], -1)


def decode(raw, prior):
    return torch.cat([prior + raw[..., :4], raw[..., 4:7], raw[..., 7:].sigmoid()], -1)


def uncertainty(pred):
    # Normalized translation, aperture, rotation and two contact probabilities.
    return pred.var(0, unbiased=False).mean(1).sqrt()


def pool(action):
    moves = translations(action)
    rot = action.expand(6, -1, -1).clone()
    eye = torch.eye(3, device=action.device)
    rot[:, :, 3:6] += .09*torch.cat([eye,-eye])[:,None]
    timing = action.expand(4, -1, -1).clone()
    timing[0, :, 6] = 1
    timing[1, :, 6] = -1
    timing[2, 2:, 6] = 1
    timing[3, 2:, 6] = -1
    place = action.expand(2,-1,-1).clone()
    place[:, :, :2] *= .5
    place[:, :, 2] = -.10
    place[0, :, 6] = 1
    place[1, 2:, 6] = -1
    return torch.cat([moves, rot, timing, place]).clamp(-1,1)


KINDS = ["policy"] + ["translate"]*8 + ["rotate"]*6 + ["timing"]*4 + ["place"]*2


def choose(costs, sigma, limit, gated):
    if not torch.isfinite(costs).all() or not torch.isfinite(sigma).all():
        return 0, "nonfinite"
    i = int(costs.mean(0).argmin())
    if i == 0:
        return 0, "best_policy"
    if gated:
        gain = costs[:, 0]-costs[:, i]
        if max(float(sigma[i]),float(sigma[0])) > float(limit):
            return 0, "uncertain"
        if gain.min() <= 0 or gain.mean() < .012 + gain.std(unbiased=False):
            return 0, "weak_gain"
    return i, "intervene"


def recovery_state(memory, touch, placing):
    """Debounce loss of bilateral contact or repeated empty closes during transport."""
    closed = memory.get("closed",False)
    if all(touch):
        memory["held"] = True
    missing = closed and not any(touch) and not placing
    memory["miss"] = memory.get("miss",0)+1 if missing else 0
    if not closed or placing:
        memory["held"] = False
    if memory["miss"] >= (2 if memory.get("held") else 4):
        memory.update(retry=2, miss=0, held=False)
    active = memory.get("retry",0)>0 and not any(touch) and not placing
    memory["retry"] = memory["retry"]-1 if active else 0
    return active


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.correction = mlp(260,30)
        self.world = nn.ModuleList([mlp(674,9) for _ in range(3)])
        self.register_buffer("limit",torch.tensor(0.))

    def corrected(self, heads, h, touch, previous):
        raw = self.correction(context(h,touch,previous))
        proposal = heads.actor(h).view(-1,4,7)
        correction = raw[:, :28].reshape_as(proposal)
        # Limit the residual outside recovery to retain the demonstration policy.
        return proposal + correction, raw[:, 28:]

    def anchored(self, heads, h, raw):
        proposal = heads.actor(h).reshape_as(raw)
        return proposal + .4*(raw-proposal)

    def plan(self, base, heads, h, z, p, touch, memory, arm):
        current = h.new_tensor([touch])
        previous = h.new_tensor([memory.get("previous",[0,0])])
        memory["previous"] = touch
        raw, phase = self.corrected(heads,h,current,previous)
        place, release = (phase.sigmoid()[0]>.5).tolist()
        retry = recovery_state(memory,touch,place or release)
        if not retry:
            raw = self.anchored(heads,h,raw)
        a = raw.clamp(-1,1)
        a[...,6] = torch.where(raw[...,6]>=0,1.,-1.)
        if retry:
            # Reopen and clear the surface for one chunk, then follow the learned correction.
            a[...,6] = -1
            if memory["retry"] == 1:
                a[...,2] = .18
                a[...,:2] *= .4
        elif all(touch) and place and not release:
            a[...,6] = 1
        actions = pool(a)
        n = len(actions)
        x, prior = dynamics_input(base,heads,h.expand(n,-1),z.expand(n,-1),actions,current.expand(n,-1))
        pred = torch.stack([decode(contact_prior(net(x),current),prior) for net in self.world])
        sigma = uncertainty(pred)
        goal = heads.goal(h)
        aperture = goal[:,3].clamp(0,1)
        if release:
            aperture = torch.ones_like(aperture)
        elif all(touch):
            aperture = aperture.new_tensor([abs(float(p[7]-p[8]))/.08])
        costs = (pred[:,:,:3]-goal[:,:3]).square().sum(2)
        costs += .35*(pred[:,:,3]-aperture).square()
        # Match expected short-horizon rotation to corrected policy angular intent.
        costs += .12*(pred[:,:,4:7]-a[:,:,3:6].mean(1)*2).square().sum(2)
        if all(touch) and not release:
            costs += .25*(1-pred[:,:,7:]).mean(2)
        if release:
            costs += .15*pred[:,:,7:].mean(2)
        if not place and not release:
            costs[:, -2:] += 1.
        if all(touch) and not release:
            costs[:, (actions[:,:,6]<0).any(1)] += .5
        costs += .12*(actions-a).square().mean((1,2))
        if arm == "actor" or retry:
            i, reason = 0, "recover" if retry else "direct"
        else:
            i, reason = choose(costs,sigma,self.limit,arm=="gated")
        memory["closed"] = bool(actions[i,-1,6]>0)
        return actions[i], dict(choice=KINDS[i], reason=reason, recovery=retry, place=place or release,
                                uncertainty=float(sigma[i]) if torch.isfinite(sigma[i]) else 0.)
