"""Trajectory bootstrap, hard-window learning and independent uncertainty calibration."""
import json
import numpy as np
import torch
import torch.nn.functional as F
from .protocol_v39 import DATA,WEIGHTS,FOCUS,MINE
from .models_v38 import World
from .train_v38 import samples,dataset


def groups():
    original,rollouts,calibration = [],[],[]
    for _,data in dataset():
        for e in data["episodes"]:
            rows = list(samples(e))+list(samples(dict(e,rows=e["post"])))
            (calibration if e["stream"]==382 else original).append(rows)
    for suite,tasks in FOCUS.items():
        for t in tasks:
            name = f"{suite}_{t}.json"
            entries = json.loads((DATA/"mined"/name).read_text())
            starts = json.loads((DATA/name).read_text())["episodes"]
            if [(r["sha"],r["stream"]) for r in entries]!=[
                    (r["sha"],r["stream"]) for r in starts if r["stream"] in MINE]:
                raise ValueError("Unexpected hard example source")
            rollouts.extend(r["rows"] for r in entries)
    return original,rollouts,calibration


def tensors(episodes):
    rows = [row for ep in episodes for row in ep]
    x,a,d,y,k = [torch.tensor(np.asarray(v),dtype=torch.float32) for v in zip(*rows)]
    return x,a,d,y,k.long()


def fit(episodes,seed,hard):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Resample trajectories, keeping all original examples at least once.
    boot = episodes+[episodes[i] for i in rng.integers(len(episodes),size=len(episodes)//2)]
    x,a,d,y,k = tensors(boot)
    model = World()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.002))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.002)
    counts = torch.bincount(k,minlength=6).float().clamp_min(1)
    wt = (counts.max()/counts).pow(.55 if hard else .35).clamp_max(10)
    difficulty = torch.ones(len(x))
    for epoch in range(30):
        if hard and epoch in (12,22):
            with torch.no_grad():
                _,v,c = model(x,a)
                error = (v.sigmoid()-y).abs()+1-c.softmax(1).gather(1,k[:,None]).flatten()
                difficulty = 1.+1.5*(error>torch.quantile(error,.83)).float()
        for b in torch.randperm(len(x)).split(384):
            xb = x[b].clone()
            if hard:
                # Same jitter in both object-relative vectors preserves geometry.
                xb[:,6:12] += (.009*torch.randn(len(b),3)).repeat(1,2)
            delta,done,cls = model(xb,a[b])
            reg = F.smooth_l1_loss(delta,d[b].clamp(-4,4))
            check = F.binary_cross_entropy_with_logits(done,y[b],reduction="none",
                                                        pos_weight=torch.tensor(3.))
            kind = F.cross_entropy(cls,k[b],weight=wt,reduction="none")
            loss = 4*reg+((check+kind)*difficulty[b]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            optimizer.step()
    return model.eval()


@torch.no_grad()
def calibrate(models,episodes):
    x,a,d,y,k = tensors(episodes)
    pred,logits,classes = [torch.stack(p) for p in zip(*(m(x,a) for m in models))]
    temp,bias = min(((t,b) for t in (.65,1.,1.35,1.7) for b in np.arange(-2.,1.6,.2)),
                    key=lambda v:float((((logits.mean(0)+v[1])/v[0]).sigmoid()-y).square().mean()))
    spread = pred[:,:,:6].std(0,unbiased=False).norm(dim=1)*10
    err = (pred.mean(0)[:,:6]-d[:,:6]).norm(dim=1)*10
    high = spread>=spread.quantile(.8)
    cm = torch.bincount(6*k+classes.mean(0).argmax(1),minlength=36).reshape(6,6)
    return dict(temp=temp,bias=float(bias),threshold=float(spread.quantile(.8)),
                low_mm=float(err[~high].mean()),high_mm=float(err[high].mean()),
                brier=float((((logits.mean(0)+bias)/temp).sigmoid()-y).square().mean()),
                recall=float((cm.diag()/cm.sum(1).clamp_min(1)).mean()),n=len(x))


def main():
    torch.set_num_threads(1)
    original,rollouts,cal = groups()
    baseline = [fit(original,i,False) for i in (391,392,393)]
    ensemble = [fit(original+rollouts,i,True) for i in (391,392,393)]
    stats = dict(original=sum(map(len,original)),added=sum(map(len,rollouts)),
                 baseline=calibrate(baseline,cal),ensemble=calibrate(ensemble,cal))
    torch.save(dict(ensemble=[m.state_dict() for m in ensemble],baseline=[m.state_dict() for m in baseline],
                    stats=stats),WEIGHTS)
    print(stats)


if __name__=="__main__":
    main()
