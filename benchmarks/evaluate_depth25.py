"""Hold out every plant frame. Score only withheld real sensor samples."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase25 import read,sparse,surface,SPEC,digest,PLAN
from rua.pyramid import load,supported_depth


def score(values):
    x = torch.cat(values)
    return dict(count=len(x),mean=x.mean().item(),median=x.median().item(),p95=torch.quantile(x,.95).item())


@torch.inference_mode()
def evaluate(cache,out):
    torch.set_num_threads(2)
    spec = json.loads((out/"joint.json").read_text())
    name = SPEC["rgbd_test"]
    record = json.loads((cache/(name+".json")).read_text())
    if (record["scene"]!=name or record["archive"]==spec["depth"]["archive"]
            or spec["plan"]!=digest(PLAN) or spec["depth"]["scene"]==name):
        raise ValueError("invalid depth holdout")
    rgb,xyz = read(cache/(name+".npz"),record["sha256"],("rgb","xyz"))
    nets = [load(out,r["file"],r["digest"]) for r in spec["runs"]]
    observed,hidden = sparse(xyz,torch.Generator().manual_seed(2525))
    truth,valid = surface(xyz)
    report = dict(source=record,weights=digest(out/"joint.json"),seed=2525)
    retained,local = [],[]
    for kind in ("joint","no_rgb","mismatched","rgb_only"):
        distance,angle,reference = [],[],[]
        for start in range(0,len(rgb),32):
            s = slice(start,start+32)
            color,points = rgb[s],observed[s]
            if kind=="no_rgb":
                color = torch.full_like(color,128)
            if kind=="mismatched":
                color = rgb[(torch.arange(start,start+len(color))+len(rgb)//2)%len(rgb)]
            if kind=="rgb_only":
                points = torch.zeros_like(points)
            vals = [net.rgbd(color,points) for net in nets]
            z = torch.stack([v[0] for v in vals]).mean(0)[...,0]
            n = F.normalize(torch.stack([v[1] for v in vals]).mean(0),dim=-1)
            ok = hidden[s]
            if kind=="joint":
                keep = ok&supported_depth(points[...,2],z)
                retained.append((z-xyz[s,...,2]).abs()[keep]*1000)
                local.append((vals[0][2][...,0]-xyz[s,...,2]).abs()[keep]*1000)
            distance.append((z-xyz[s,...,2]).abs()[ok]*1000)
            angle.append(torch.rad2deg(torch.acos((truth[s]*n).sum(-1).clamp(-1,1)))[ok&valid[s]])
            reference.append((vals[0][2][...,0]-xyz[s,...,2]).abs()[ok]*1000)
        report[kind] = dict(depth_mm=score(distance),normal_deg=score(angle))
        if kind=="joint":
            report["local_mean_mm"] = score(reference)
    report["supported"] = dict(depth_mm=score(retained),local_mean_mm=score(local))
    (out/"depth.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
