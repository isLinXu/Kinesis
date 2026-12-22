"""Appearance strata chosen without errors, per-episode pairing and single-view ablation."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.fuse_phase24 import prior
from benchmarks.train_phase24 import dataset,predict,digest,inputs
from benchmarks.audit_phase24 import summary,errors
from rua.aligned_vla import CalibratedPredictor
from rua.detail_policy import Forecast,blend


def strata(episodes,images):
    train = [r for r in episodes if r["split"]=="train"]
    test = [r for r in episodes if r["split"]=="test"]
    def features(rows):
        x = images[[r["start"] for r in rows],0,0,:,:,:3].float().numpy()
        return x.reshape(len(x),8,2,8,2,3).mean((2,4)).reshape(len(x),-1)/255
    d = cdist(features(test),features(train)).min(axis=1)/np.sqrt(192)
    far = set(np.argsort(-d,kind="stable")[:(len(test)+3)//4].tolist())
    return [(r,float(d[i]),"far" if i in far else "near") for i,r in enumerate(test)]


@torch.inference_mode()
def masked(model,data,ids,j):
    outputs = []
    for ix in ids.split(512):
        images,lang,body = inputs(data,ix)
        images[:,j].zero_()
        outputs.append(torch.stack([n(images,lang,body) for n in model.models]).mean(0))
    return torch.cat(outputs).numpy()


def audit(src,cache,out):
    torch.set_num_threads(2)
    meta = json.loads((src/"manifest.json").read_text())
    fusion = json.loads((out/"fusion.json").read_text())
    domains,_ = dataset(src,cache)
    policy = CalibratedPredictor()
    if fusion["prior"]!=policy.checkpoint or fusion["models"]!=digest(out/"models.json"):
        raise ValueError("policy changed")
    rows,values = [],{"far":[],"near":[]}
    for m,data in zip(meta,domains):
        name = m["name"]
        partition = strata(m["episodes"],data[0])
        model = Forecast(name,out)
        frames = np.load(src/name/"rgb.npy",mmap_mode="r")
        ids = torch.where((data[5]==2)&data[4])[0]
        truth = data[3][ids].numpy()
        base = prior(policy,name,frames,data,ids)
        detail = torch.stack([predict(net,data,ids) for net in model.models]).mean(0).numpy()
        weights = fusion["domains"][name]["weights"]
        predictions = dict(prior=base,fused=blend(base,detail,weights),detail=detail,
                           no_external=masked(model,data,ids,0),no_wrist=masked(model,data,ids,1))
        scores = {k:errors(p,truth) for k,p in predictions.items()}
        for r,d,group in partition:
            a,b = np.searchsorted(ids.numpy(),[r["start"],r["end"]])
            if b==a:
                raise ValueError("no valid horizon")
            block = {k:e[a:b] for k,e in scores.items()}
            rows.append(dict(name=name,episode=r["id"],group=group,distance=d,
                             prior=summary(block["prior"]),fused=summary(block["fused"])))
            values[group].append(block)
    aggregate = {g:{k:summary(np.concatenate([r[k] for r in v])) for k in v[0]} for g,v in values.items()}
    for name in ("prior","fused","detail"):
        combined = summary(np.concatenate([r[name] for v in values.values() for r in v]))
        for key,value in combined.items():
            np.testing.assert_allclose(value,fusion["test"][name][key],atol=1e-6)
    result = dict(fusion=digest(out/"fusion.json"),aggregate=aggregate,episodes=rows)
    (out/"appearance.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
