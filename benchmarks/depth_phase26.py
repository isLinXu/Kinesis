"""Fit masked native-resolution depth and calibrate on disjoint episodes."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.demo_cache26 import episode
from rua.ray_depth import patches,RayDepth


def samples(cache,index):
    rng = np.random.default_rng(2600)
    groups = {}
    for r in index:
        if not r["keep"]:
            continue
        with episode(cache,r) as data:
            for view in ("static","gripper"):
                g = groups.setdefault((r["split"],view),[])
                for rgb,z in zip(data["rgb_"+view],data["depth_"+view]):
                    v,u = np.nonzero(z[2:-2,2:-2]>0)
                    i = rng.choice(len(v),min(len(v),128),replace=False)
                    v,u = v[i]+2,u[i]+2
                    x,b,ok = patches(rgb,z,v,u,view=="gripper")
                    g.append(np.c_[x[ok],(z[v,u]-b)[ok]*1000])
    return {k:torch.from_numpy(np.concatenate(v)) for k,v in groups.items()}


def score(y,error,band):
    accepted = band<=10
    return dict(samples=len(y),median_baseline_mae=float(y.abs().mean()),mae=float(error.mean()),
                p95=float(error.quantile(.95)),coverage=float((error<=band).float().mean()),
                median_radius=float(band.median()),kept=int(accepted.sum()),
                accepted_mae=float(error[accepted].mean()) if accepted.any() else None)


def train(cache,out):
    torch.set_num_threads(2)
    torch.manual_seed(2601)
    data = samples(cache,json.loads((out/"index.json").read_text())["episodes"])
    train = torch.cat([v for (split,_),v in data.items() if split=="train"])
    net = RayDepth()
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    for epoch in range(12):
        for ids in torch.randperm(len(train)).split(1024):
            batch = train[ids]
            mu,b = net(batch[:,:-1])
            loss = ((mu-batch[:,-1]).abs()/b+b.log()).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch,float(loss.detach()),flush=True)
    report = dict(train=len(train))
    with torch.no_grad():
        for view in ("static","gripper"):
            for split in ("cal","test"):
                a = data[split,view]
                mu,b = net(a[:,:-1])
                error = (mu-a[:,-1]).abs()
                if split=="cal":
                    q = float((error/b).quantile(.90,interpolation="higher"))
                    report[view] = dict(q=q,cal=len(a))
                else:
                    report[view].update(score(a[:,-1],error,q*b))
    torch.save(net.state_dict(),out/"rays.pt")
    (out/"depth.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    train(*map(Path,sys.argv[1:]))
