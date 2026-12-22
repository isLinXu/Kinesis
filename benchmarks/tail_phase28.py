"""Compare selective error at a frozen threshold and an equal evaluation budget."""
import sys
import json
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.xyz_phase26 import frames,K,DIST
from benchmarks.demo_cache26 import episode,digest
from rua.ray_depth import RayDepth
from rua.tail_depth import features,classifier

ROOT = Path(__file__).resolve().parent/"results"


def samples(net,spec,images,rng,view):
    for rgb,z in images:
        v,u = np.nonzero(z[2:-2,2:-2]>0)
        j = rng.choice(len(v),min(len(v),1024 if view=="tum" else 128),replace=False)
        v,u = v[j]+2,u[j]+2
        ok,p,w,x = features(net,spec,rgb,z,v,u,view)
        err = abs(p-z[v[ok],u[ok]])*1000
        if view=="tum":
            xy = cv2.undistortPoints(np.c_[u[ok],v[ok]].astype("f").reshape(-1,1,2),K,DIST)
            err *= np.sqrt(1+(xy**2).sum((1,2)))
        yield np.c_[x,w,err].astype("f")


def collect(tum,cache):
    model = RayDepth()
    spec = json.loads((ROOT/"phase27/sensor.json").read_text())
    path = ROOT/"phase26/rays.pt"
    if digest(path)!=spec["weights"]:
        raise ValueError("unmatched backbone")
    model.load_state_dict(torch.load(path,weights_only=True))
    blocks = {}
    rng = np.random.default_rng(2610)
    for scene in ("desk","plant"):
        src = tum/(scene+"-full.tgz")
        if digest(src)!=json.loads((ROOT/"phase26/xyz.json").read_text())[scene]["source"]:
            raise ValueError("archive mismatch")
        rows = list(samples(model,spec["tum"]["adapter"],frames(src,scene),rng,"tum"))
        if scene=="desk":
            blocks["tum"] = dict(train=rows[:29],cal=rows[29:])
        else:
            blocks["tum"]["test"] = rows
    index = json.loads((ROOT/"phase27/index.json").read_text())["episodes"]
    for view in ("static","gripper"):
        group = blocks[view] = {}
        split_rng = np.random.default_rng(2701)
        train_rng = np.random.default_rng(2801)
        for row in index:
            part = row.get("cohort",row["split"])
            with episode(cache,row) as a:
                images = zip(a["rgb_"+view],a["depth_"+view])
                rng = train_rng if part=="train" else split_rng
                group.setdefault(part,[]).extend(samples(model,spec[view]["adapter"],images,rng,view))
    return {k:{p:torch.from_numpy(np.concatenate(b)) for p,b in g.items()} for k,g in blocks.items()}


def metrics(err):
    return dict(n=len(err),mae=float(err.mean()),p95=float(err.quantile(.95)),
                p99=float(err.quantile(.99)),over20=float((err>20).float().mean()))


def evaluate(tum,cache,out):
    torch.manual_seed(2802)
    torch.set_num_threads(2)
    groups = collect(tum,cache)
    net = classifier()
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    train = torch.cat([v["train"] for v in groups.values()])
    for _ in range(10):
        for a in torch.randperm(len(train)).split(1024):
            x = train[a]
            logits = net(x[:,:15]).flatten()
            loss = F.binary_cross_entropy_with_logits(logits,(x[:,-1]>10).float())
            opt.zero_grad()
            loss.backward()
            opt.step()
    thresholds,report = {},{}
    with torch.no_grad():
        for view,g in groups.items():
            def score(x):
                return net(x[:,:15]).flatten().sigmoid()
            cutoff = float(score(g["cal"]).quantile(.80))
            thresholds[view] = cutoff
            report[view] = dict(train=len(g["train"]),cal=len(g["cal"]),threshold=cutoff)
            for part,x in g.items():
                if part in ("train","cal"):
                    continue
                keep = score(x)<=cutoff
                err = x[:,-1]
                old = torch.argsort(x[:,-2],stable=True)[:int(keep.sum())]
                report[view][part] = dict(all=metrics(err),guard=metrics(err[keep]),width=metrics(err[old]))
    torch.save(dict(state=net.state_dict(),threshold=thresholds),out/"guard.pt")
    (out/"tail.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
