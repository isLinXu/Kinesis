"""Paired episode bootstrap within each real source. Keep frame weighting."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase23 import dataset,predict,digest
from rua.aligned_vla import Predictor


def interval(groups,repeats=4000):
    rng = np.random.default_rng(23)
    draws = []
    for rows in groups:
        block = np.asarray(rows,dtype=float)
        draws.append(block[rng.integers(len(rows),size=(repeats,len(rows)))].sum(axis=1))
    def rmse(x):
        return np.sqrt(x[...,1:]/x[...,:1])
    sample = rmse(sum(draws))
    full = np.concatenate(groups)
    observed = rmse(full.sum(axis=0))
    out = dict(episodes=len(full),frames=int(full[:,0].sum()),control=observed[0])
    for i,key in enumerate(("mixed","routed","no_image"),1):
        delta = sample[:,i]-sample[:,0]
        out[key] = dict(action=observed[i],difference=observed[i]-observed[0],
                        interval95=np.quantile(delta,[.025,.975]).tolist(),
                        wins=int((full[:,1+i]<full[:,1]).sum()))
    return out


def paired(root,out):
    torch.set_num_threads(1)
    policy = Predictor(out)
    fit = json.loads((out/"fit.json").read_text())
    if digest(root/"manifest.json")!=fit["source"]:
        raise ValueError("changed source")
    data,_,_ = dataset(root)
    cohorts = {"all":[],"novel":[]}
    by_source = {}
    offset = 0
    for i,m in enumerate(json.loads((root/"manifest.json").read_text())):
        name = m["name"]
        ids = torch.where((data[3]==i)&(data[6]==2))[0]
        w = torch.tensor(policy.config["domains"][name]["mix"])[:,None,None]
        p = torch.stack([predict(net,data,ids)[:,:7] for net in policy.models])
        blank = torch.stack([predict(net,data,ids,True)[:,:7] for net in policy.models])
        pred = torch.stack([p[1::2].mean(0),p[::2].mean(0),(p*w).sum(0),(blank*w).sum(0)])
        error = (pred-data[4][ids,0]).square().double().mean(2).T.numpy()
        rows = {"all":[],"novel":[]}
        for episode in m["episodes"]:
            if episode["split"]!="test":
                continue
            a,b = offset+episode["start"],offset+episode["end"]
            lo,hi = np.searchsorted(ids.numpy(),[a,b])
            if hi-lo!=b-a:
                raise ValueError("invalid episode")
            row = [b-a,*error[lo:hi].sum(0)]
            rows["all"].append(row)
            if data[7][a]:
                rows["novel"].append(row)
        offset += m["frames"]
        by_source[name] = interval([rows["all"]])
        for key,block in rows.items():
            if block:
                cohorts[key].append(block)
    result = {key:interval(blocks) for key,blocks in cohorts.items()}
    for key,r in result.items():
        for mode in ("mixed","routed","no_image"):
            np.testing.assert_allclose(r[mode]["action"],fit["test"][key][mode]["action"],atol=1e-6)
    result.update(domains=by_source,checkpoint=policy.checkpoint,repeats=4000,seed=23)
    (out/"paired.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    paired(Path(sys.argv[1]),Path(sys.argv[2]))
