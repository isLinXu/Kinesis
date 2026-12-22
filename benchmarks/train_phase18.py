"""Fit language/region, waypoint, translation and finger heads. Scene-disjoint evaluation."""
import sys
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.multitask import parse, STAGES, TASKS
from benchmarks.dataset18 import SCALE


def stream(root,split):
    m = json.loads((root/"manifest.json").read_text())
    if m["scale"]!=SCALE or m["tasks"]!=list(TASKS) or m["stages"]!=STAGES:
        raise ValueError("incompatible corpus")
    seen = set()
    for r in m["shards"]:
        ids = range(r["start"],r["start"]+r["count"])
        if seen.intersection(ids):
            raise ValueError("scene leakage")
        seen.update(ids)
    for r in m["shards"]:
        if r["split"]!=split:
            continue
        with np.load(root/r["file"],allow_pickle=False) as f:
            a = dict(f)
        n = r["count"]
        s = a["steps"]
        if (s.ndim!=2 or s.shape!=(r["steps"],10) or not len(s)
                or not np.issubdtype(s.dtype,np.integer)
                or not np.isin(s[:,8],[-1,0,1]).all() or not np.isin(s[:,9],[0,1]).all()
                or np.any(np.linalg.norm(s[:,5:8]/SCALE,axis=1)>.01701)
                or not np.isfinite(a["tcp"]).all()
                or not np.isin(a["task"],np.arange(5)).all()
                or not np.isin(a["idx"],[0,1]).all()
                or not np.isin(a["colors"],np.arange(4)).all()
                or np.any(a["colors"][:,0]==a["colors"][:,1])
                or not np.array_equal(s[:,0]*10+s[:,1],np.cumsum(s[:,9])-s[:,9])
                or not np.array_equal(a["seed"],np.arange(r["start"],r["start"]+n))
                or np.any(np.diff(s[:,0])<0)
                or not np.array_equal(s[s[:,9]==1,:2],np.indices((n,10)).reshape(2,-1).T)
                or not np.isfinite(a["goals"]).all()):
            raise ValueError("invalid episodes")
        yield a


def features(a):
    names,bits = zip(*(parse(t) for t in a["text"]))
    ids = np.arange(len(names))
    ctx = np.c_[np.ones(len(ids)),a["tcp"][ids,a["idx"]],a["raised"]]
    return np.asarray(names),np.asarray(bits),ctx


def fit(root):
    contexts,targets,labels,words = [],[],[],[]
    matches = np.zeros((4,4,2))
    stats = np.zeros((10,5))
    for a in stream(root,"train"):
        names,bits,x = features(a)
        contexts.append(x)
        targets.append(a["goals"])
        labels.append(a["task"])
        words.append(bits)
        for j in range(2):
            np.add.at(matches,(names,a["colors"][:,j],(a["idx"]==j).astype(int)),1)
        s = a["steps"]
        for i in range(10):
            b = s[s[:,1]==i]
            delta = a["goals"][b[:,0],i]-b[:,2:5]/SCALE
            cmd = b[:,5:8]/SCALE
            # Estimate gain only on unsaturated actions.
            ok = np.linalg.norm(cmd,axis=1)<.0138
            stats[i] += [(delta[ok]*cmd[ok]).sum(),(delta[ok]**2).sum(),b[:,8].sum(),len(b),b[:,9].sum()]
    x,y,t,w = map(np.concatenate,(contexts,targets,labels,words))
    goals = []
    for k in range(5):
        if np.linalg.matrix_rank(x[t==k])<5:
            raise ValueError("missing task coverage")
        weights = np.linalg.lstsq(x[t==k],y[t==k].reshape(-1,30),rcond=None)[0]
        goals.append(weights.reshape(5,10,3).transpose(1,0,2).round(8).tolist())
    return dict(goals=goals,language=np.linalg.lstsq(w,np.eye(5)[t],rcond=None)[0].round(8).tolist(),
                match=(matches[:,:,1]/matches.sum(2)).tolist(),gain=(stats[:,0]/stats[:,1]).round(6).tolist(),
                grip=(stats[:,2]/stats[:,3]).tolist(),duration=(stats[:,3]/stats[:,4]).round(3).tolist(),
                episodes=len(t),steps=int(stats[:,3].sum()))


def evaluate(root,model,split):
    total,correct,count,err = 0,0,0,0.
    for a in stream(root,split):
        names,bits,x = features(a)
        task = (bits@model["language"]).argmax(1)
        idx = np.asarray(model["match"])[names[:,None],a["colors"]].argmax(1)
        total += len(task)
        correct += int(((task==a["task"])&(idx==a["idx"])).sum())
        x[:,1:4] = a["tcp"][np.arange(len(idx)),idx]
        goals = np.einsum("ni,nsij->nsj",x,np.asarray(model["goals"])[task])
        s = a["steps"]
        stage = s[:,1]
        d = goals[s[:,0],stage]-s[:,2:5]/SCALE
        limit = np.where((stage>=3)&(stage<=5),.014,.017)
        pred = d*np.minimum(np.asarray(model["gain"])[stage],limit/np.maximum(1e-9,np.linalg.norm(d,axis=1)))[:,None]
        err += float(np.square(pred-s[:,5:8]/SCALE).sum())
        count += len(s)
    return dict(episodes=total,correct=correct,steps=count,rmse_mm=1000*(err/count)**.5)


if __name__=="__main__":
    root = Path(sys.argv[1])
    m = fit(root)
    m["metrics"] = {split:evaluate(root,m,split) for split in ("validation","test")}
    print(m["metrics"],m["gain"],m["duration"])
    with open(sys.argv[2],"x") as f:
        json.dump(m,f,allow_nan=False,indent=2)
