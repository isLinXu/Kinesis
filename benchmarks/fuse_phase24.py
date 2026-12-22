"""Validation-only fusion, with an independent fallback for each output type."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase24 import dataset,predict,digest
from benchmarks.audit_phase24 import errors,summary
from rua.aligned_vla import CalibratedPredictor
from rua.detail_policy import Forecast,blend

def select(base,new,y):
    costs = np.stack([errors(base+w*(new-base),y).mean(0) for w in (0,.25,.5,.75,1)])
    return (np.argmin(costs,axis=0)*.25).tolist()


@torch.inference_mode()
def prior(policy,name,frames,data,ids):
    cfg = policy.config["domains"][name]
    batches = []
    for ix in ids.split(512):
        x = frames[:,ix.numpy()].reshape(2,-1,8,3,8,3,3).mean((3,5)).astype("u1")
        x = x.swapaxes(0,1).reshape(len(ix),384)
        rgb = (x-np.array(cfg["rgb_mean"],"f"))/np.array(cfg["rgb_std"],"f")
        body = torch.nn.functional.pad(data[2][ix],(0,13))
        args = (torch.from_numpy(rgb),data[1][ix],body,torch.full((len(ix),),cfg["index"]))
        row = torch.zeros(len(ix),13)
        for net,w in zip(policy.models,cfg["mix"]):
            cmd,delta = net(*args)
            row += torch.cat((delta,cmd[:,0]),1)*w
        row[:,3:6] *= policy.gains[name]
        batches.append(row.numpy())
    return np.concatenate(batches)


def fuse(src,cache,out):
    torch.set_num_threads(2)
    datasets,configs = dataset(src,cache)
    policy = CalibratedPredictor()
    meta = json.loads((src/"manifest.json").read_text())
    log = dict(prior=policy.checkpoint,models=digest(out/"models.json"),domains={})
    all_scores = {}
    for m,data in zip(meta,datasets):
        name = m["name"]
        frames = np.load(src/name/"rgb.npy",mmap_mode="r")
        cfg = policy.config["domains"][name]
        for k in ("action_std","action_mean","state_std","state_mean"):
            if cfg[k]!=configs[name][k]:
                raise ValueError("normalizer mismatch")
        candidate = Forecast(name,out)
        row = dict(fps=m["fps"],rotation_gain=policy.gains[name])
        for split,code in (("validation",1),("test",2)):
            ids = torch.where((data[5]==code)&data[4])[0]
            y = data[3][ids].numpy()
            old = prior(policy,name,frames,data,ids)
            new = torch.stack([predict(net,data,ids) for net in candidate.models]).mean(0).numpy()
            if code==1:
                row["weights"] = select(old,new,y)
            predictions = dict(prior=old,detail=new,fused=blend(old,new,row["weights"]))
            row[split] = {}
            for key,x in predictions.items():
                values = errors(x,y)
                row[split][key] = summary(values)
                if code==2:
                    all_scores.setdefault(key,[]).append(values)
                    all_scores.setdefault("novel_"+key,[]).append(values[data[6][ids].numpy()])
        log["domains"][name] = row
    log["test"] = {k:summary(np.concatenate(v)) for k,v in all_scores.items()}
    (out/"fusion.json").write_text(json.dumps(log,indent=2,allow_nan=False))


if __name__=="__main__":
    fuse(*map(Path,sys.argv[1:]))
