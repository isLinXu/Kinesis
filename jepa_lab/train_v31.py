"""Offline feedback policy specialization using 20 Hz domain-4 demonstrations."""
from pathlib import Path
import json
import torch
from torch.nn import functional as F
from .models_v3 import KinesisJEPAv3
from .v31 import ControlHeads, physical, features, action_loss, rollout_delta

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "jepa_lab/checkpoints"


def windows(ep):
    n = len(ep["actions"])-4
    if n <= 0:
        raise ValueError("Need four controls and an observed endpoint")
    a = ep["actions"][torch.arange(n)[:, None]+torch.arange(4)]
    return a, physical(ep["proprio"][:n], ep["proprio"][4:])


@torch.no_grad()
def prepare(base, episodes):
    chunks = []
    for ep in episodes:
        if ep["domain_id"] != 4 or abs(ep["dt"]-.05)>1e-6:
            raise ValueError("Expected 20 Hz LIBERO domain 4")
        p = ep["proprio"]
        ids = torch.full((len(p),), 4, dtype=torch.long)
        z = base.encode(ep["vis_dual"].float(), p, ids)
        actions, target = windows(ep)
        n = len(actions)
        x = features(z[:n], base.norm_proprio(p, ids)[:n], ep["text_emb"].expand(n,-1), torch.arange(n))
        # Emphasize switching, holding and lifting. Keep unsuccessful episodes for physics.
        close = actions[..., 6] > 0
        weight = 1. + 3*(close.any(1) != close.all(1)).float() + .5*close.any(1).float()
        weight += (close.any(1) & (target[:, 2]>.1)).float()
        chunks.append((x, actions, target, z[4:]-z[:n], rollout_delta(base, z[:n], actions),
                       weight*(1. if ep["success"] else .1), physical(p[:n], p[:n])))
    return tuple(torch.cat(v) for v in zip(*chunks))


@torch.no_grad()
def evaluate(net, data):
    x, a, y, delta, rollout, _, hold = data
    h = net.context(x)
    pred = net.predict(h, a, rollout)
    def metrics(p):
        return dict(eef_error_mm=float((p[:, :3]-y[:, :3]).norm(dim=1).mean()*50),
                    aperture_mae_mm=float((p[:, 3]-y[:, 3]).abs().mean()*80),
                    open_accuracy=float(((p[:, 3]>.5)==(y[:, 3]>.5)).float().mean()))
    def policy_metrics(out):
        return dict(motion_mae=float((out[..., :6]-a[..., :6]).abs().mean()),
                    grip_accuracy=float(((out[..., 6]>0)==(a[..., 6]>0)).float().mean()))
    inverse = net.inverse(torch.cat([h, delta],1)).view_as(a)
    return dict(n=len(x), forward=metrics(pred), hold=metrics(hold), goal=metrics(net.goal(h)),
                policy=policy_metrics(net.policy(h)), inverse=policy_metrics(inverse))


def main():
    torch.set_num_threads(2)
    torch.manual_seed(310)
    blob = torch.load(CKPT/"v3_contrast.pt", map_location="cpu", weights_only=True)
    base = KinesisJEPAv3(blob["domain_stats"], **blob["config"])
    base.load_state_dict(blob["state_dict"])
    base.eval().requires_grad_(False)
    episodes = torch.load(ROOT/"jepa_lab/data/shards/sim_libero_human.pt", weights_only=False)["episodes"]
    train, val = ([e for e in episodes if e["split"] == split] for split in ("train","val"))
    print("Encoding",len(train),len(val),flush=True)
    x, a, y, delta, dz, weights, _ = prepare(base, train)
    validation = prepare(base, val)
    net = ControlHeads()
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1200, eta_min=.0001)
    curve = []
    for step in range(1200):
        i = torch.randint(len(x), (128,))
        h = net.context(x[i] + .025*torch.randn_like(x[i]))
        pred = net.predict(h, a[i], dz[i])
        goal = net.goal(h)
        forward = F.smooth_l1_loss(pred, y[i], beta=.08)
        inverse = action_loss(net.inverse(torch.cat([h, delta[i]], 1)), a[i]).mean()
        actor = action_loss(net.actor(h), a[i])
        reach = F.smooth_l1_loss(goal, y[i], beta=.08, reduction="none").mean(1)
        loss = ((actor+reach)*weights[i]).mean() + 2*forward + .5*inverse
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if (step+1)%200==0:
            curve.append(dict(step=step+1, loss=loss.item(), forward=forward.item(), inverse=inverse.item()))
            print(curve[-1],flush=True)
    report = dict(seed=310, domain=4, train_episodes=len(train), train_windows=len(x),
                  val_episodes=len(val), curve=curve, validation=evaluate(net.eval(), validation))
    print(report["validation"])
    tmp = CKPT/"v31.tmp.pt"
    torch.save(dict(version="3.1", config=blob["config"], domain_stats=blob["domain_stats"],
                    state_dict=base.state_dict(), heads=net.state_dict(), report=report), tmp)
    tmp.replace(CKPT/"v31.pt")
    (ROOT/"benchmarks/results/v31.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
