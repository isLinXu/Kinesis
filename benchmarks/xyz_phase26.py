"""Independent calibrated TUM transfer at native 640x480. No model updates."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.rgbd_phase25 import K,DIST,associate
from rua.ray_depth import RayDepth,patches,project


def frames(path,scene):
    with tarfile.open(path,"r:gz") as tar:
        files = {"rgb":{},"depth":{}}
        for m in tar:
            p = Path(m.name)
            if p.suffix==".png" and p.parent.name in files and p.parts[0]=="rgbd_dataset_freiburg1_"+scene:
                files[p.parent.name][float(p.stem)] = m
        pairs = associate(**files)[::10]
        selected = {files[k][t].name for r in pairs for k,t in zip(files,r)}
        if not pairs:
            raise ValueError("missing scene")
        images = {m.name:cv2.imdecode(np.frombuffer(tar.extractfile(m).read(),"u1"),-1)
                  for m in tar.getmembers() if m.name in selected}
        for t,u in pairs:
            rgb = images[files["rgb"][t].name][:,:,::-1]
            z = images[files["depth"][u].name].astype("f")/5000
            z[(z<.25)|(z>5)] = 0
            yield rgb,z


@torch.inference_mode()
def evaluate(root,out):
    torch.set_num_threads(1)
    rng = np.random.default_rng(2610)
    net = RayDepth()
    net.load_state_dict(torch.load(out/"rays.pt",weights_only=True))
    stats = {}
    for scene in ("desk","plant"):
        path = root/(scene+"-full.tgz")
        rows = []
        for rgb,z in frames(path,scene):
            v,u = np.nonzero(z[2:-2,2:-2])
            j = rng.choice(len(v),1024,replace=False)
            v,u = v[j]+2,u[j]+2
            x,base,ok = patches(rgb,z,v,u,False)
            mu,b = net(torch.from_numpy(x[ok]))
            ray = cv2.undistortPoints(np.c_[u[ok],v[ok]].astype("f").reshape(-1,1,2),K,DIST).reshape(-1,2)
            truth = z[v[ok],u[ok]]
            pred = (base[ok]+mu.numpy()/1000).clip(.25,5)
            xyz,spread = project(ray,pred,b.numpy()/1000,np.eye(3))
            ref,_ = project(ray,truth,np.zeros_like(truth),np.eye(3))
            rows.append(np.c_[np.linalg.norm(xyz-ref,axis=1),np.trace(spread,axis1=1,axis2=2)**.5,
                              np.abs(base[ok]-truth)*np.linalg.norm(np.c_[ray,np.ones(len(ray))],axis=1)])
        error,scale,baseline = np.concatenate(rows).T*1000
        with path.open("rb") as f:
            stats[scene] = dict(source=hashlib.file_digest(f,"sha256").hexdigest(),frames=len(rows),samples=len(error))
        if scene=="desk":
            q = float(np.quantile(error/scale,.9,method="higher"))
            # Exploratory safeguard. Select estimator on early frames and
            # recalibrate its interval on disjoint later frames.
            cut = sum(map(len,rows[:len(rows)//2]))
            fallback = baseline[:cut].mean()<error[:cut].mean()
            selected = baseline if fallback else error
            routed_q = float(np.quantile(selected[cut:]/scale[cut:],.9,method="higher"))
            stats[scene].update(q=q,fallback=bool(fallback),routed_q=routed_q)
        else:
            selected = baseline if fallback else error
            stats[scene].update(routed_mm=selected.mean(),routed_coverage=(selected<=routed_q*scale).mean())
            keep = q*scale<=10
            stats[scene].update(mean_mm=error.mean(),baseline_mm=baseline.mean(),p95_mm=np.quantile(error,.95),
                                coverage=(error<=q*scale).mean(),accepted=int(keep.sum()),
                                accepted_mm=error[keep].mean(),accepted_baseline=baseline[keep].mean())
    (out/"xyz.json").write_text(json.dumps(stats,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
