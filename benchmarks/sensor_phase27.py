"""Fit on separate frames and freeze before scoring original and fresh data."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.xyz_phase26 import frames,K,DIST
from benchmarks.demo_cache26 import episode,digest
from rua.ray_depth import RayDepth,patches
from rua.sensor_adapter import candidates,fit,route


def sample(net,images,view,rng):
    tum = view=="tum"
    for rgb,z in images:
        v,u = np.nonzero(z[2:-2,2:-2]>0)
        j = rng.choice(len(v),min(len(v),1024 if tum else 128),replace=False)
        v,u = v[j]+2,u[j]+2
        x,base,ok = patches(rgb,z,v,u,view=="gripper")
        mu,b = net(torch.from_numpy(x[ok]))
        pred,s = candidates(x[ok],mu.numpy(),b.numpy())
        error = pred+(base[ok]-z[v[ok],u[ok]])[:,None]*1000
        r = np.ones(len(pred))
        if tum:
            xy = cv2.undistortPoints(np.c_[u[ok],v[ok]].astype("f").reshape(-1,1,2),K,DIST)
            r = np.sqrt(1+(xy**2).sum((1,2)))
        yield np.c_[error,s,r]


def score(rows,spec):
    a = np.concatenate(rows)
    e,width = route(spec,a[:,:4],a[:,4])
    e,width = e*a[:,5],width*a[:,5]
    keep = width<=10
    return dict(count=len(e),baseline=float((abs(a[:,0])*a[:,5]).mean()),neural=float((abs(a[:,1])*a[:,5]).mean()),
                adapted=float(abs(e).mean()),coverage=float((abs(e)<=width).mean()),
                p95=float(np.quantile(abs(e),.95)),radius_median=float(np.median(width)),
                kept=int(keep.sum()),kept_mae=float(abs(e[keep]).mean()) if keep.any() else None)


@torch.inference_mode()
def evaluate(root,cache,out):
    torch.set_num_threads(1)
    old = Path(__file__).resolve().parent/"results/phase26"
    net = RayDepth()
    net.load_state_dict(torch.load(old/"rays.pt",weights_only=True))
    report = dict(weights=digest(old/"rays.pt"))
    rng = np.random.default_rng(2610)
    for scene in ("desk","plant"):
        path = root/(scene+"-full.tgz")
        if digest(path)!=json.loads((old/"xyz.json").read_text())[scene]["source"]:
            raise ValueError("changed TUM archive")
        rows = list(sample(net,frames(path,scene),"tum",rng))
        if scene=="desk":
            cut = len(rows)//2
            spec = fit(np.concatenate(rows[:cut])[:,:5],np.concatenate(rows[cut:])[:,:5])
        else:
            report["tum"] = dict(adapter=spec,test=score(rows,spec))
    index = json.loads((out/"index.json").read_text())["episodes"]
    for view in ("static","gripper"):
        groups = {}
        rng = np.random.default_rng(2701)
        for row in index:
            if row["split"]=="train":
                continue
            with episode(cache,row) as a:
                images = zip(a["rgb_"+view],a["depth_"+view])
                groups.setdefault(row.get("cohort",row["split"]),[]).append(np.concatenate(list(sample(net,images,view,rng))))
        spec = fit(np.concatenate(groups["cal"][:2])[:,:5],np.concatenate(groups["cal"][2:])[:,:5])
        report[view] = dict(adapter=spec,**{k:score(groups[k],spec) for k in ("test","fresh")})
    (out/"sensor.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
