"""Causal behavior cloning. This module has no interface to any physical controller."""
from pathlib import Path
import argparse
from copy import deepcopy
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_phase21 import SOURCES,digest
from rua.robot_imitation import RobotPolicy,instruction

SPLITS = ("train","validation","test")


def causal_indices(row):
    start,end = row["start"],row["end"]
    t = np.arange(start,end)
    return np.maximum(start,t-1),np.minimum(t[:,None]+np.arange(3),end-1)


def scale(x,mask):
    return x[mask].mean(0),x[mask].std(0).clip(.0001)


def domain(root, meta, number, support=None):
    path = root/meta["name"]
    if (meta!=json.loads((path/"index.json").read_text()) or
        any(digest(path/k)!=meta["files"][k] for k in ("rgb.npy","signals.npz"))):
        raise ValueError("invalid shard")
    with np.load(path/"signals.npz",allow_pickle=False) as a:
        x,y,ids = a["state"],a["action"],a["episode"]
    n = len(x)
    rgb = np.load(path/"rgb.npy",mmap_mode="r")
    if rgb.shape!=(2,n,24,24,3) or n!=meta["frames"]:
        raise ValueError("invalid camera data")
    small = np.empty((n,384),dtype="u1")
    for i in range(0,n,2048):
        block = rgb[:,i:i+2048].reshape(2,-1,8,3,8,3,3).mean((3,5))
        small[i:i+len(block[0])] = block.swapaxes(0,1).reshape(block.shape[1],-1)
    split = np.full(n,-1)
    words = np.zeros((n,256),dtype="f")
    stop = np.zeros(n,dtype="f")
    diff = np.zeros_like(x)
    target = np.zeros((n,3,7),dtype="f")
    train_text,seen = set(),set()
    for r in meta["episodes"]:
        if r["split"] not in SPLITS:
            continue
        sl = slice(r["start"],r["end"])
        if r["fingerprint"] in seen or not np.all(ids[sl]==r["id"]) or (split[sl]!=-1).any():
            raise ValueError("duplicate or overlapping episode")
        seen.add(r["fingerprint"])
        if r["split"]=="train":
            train_text.add(r["instruction"])
        prev,chunk = causal_indices(r)
        diff[sl] = x[sl]-x[prev]
        target[sl] = y[chunk]
        words[sl] = instruction(r["instruction"])
        stop[r["end"]-1] = 1.
        split[sl] = SPLITS.index(r["split"])
    # Independent check on raw samples, without trusting group labels.
    assigned = {}
    for value,s in zip(np.c_[x,y],split):
        if s>=0 and assigned.setdefault(value.tobytes(),s)!=s:
            raise ValueError("overlap across splits")
    if support is not None:
        if not set(support)<=set(ids[split==0]):
            raise ValueError("support must be training episodes")
        split[(split==0)&~np.isin(ids,list(support))] = -1
        train_text = {r["instruction"] for r in meta["episodes"] if r["id"] in support}
    train = split==0
    if not all(np.any(split==i) for i in range(3)):
        raise ValueError("empty split")
    body = np.pad(np.c_[x,diff],((0,0),(0,48-2*x.shape[1])))
    mu,sd = scale(body,train)
    center,width = scale(y,train)
    state = ((body-mu)/sd).clip(-8,8)
    target = (target-center)/width
    novel = np.zeros(n,dtype=bool)
    for r in meta["episodes"]:
        if r["split"]=="test" and r["instruction"] not in train_text:
            novel[r["start"]:r["end"]] = True
    norm = dict(state_mean=mu,state_std=sd,action_mean=center,action_std=width)
    return (small,words,state,np.full(n,number),target,stop,split,novel), {k:v.tolist() for k,v in norm.items()}


@torch.no_grad()
def evaluate(model,data,ids):
    if not len(ids):
        return None
    totals = torch.zeros(5)
    tp = fp = fn = 0
    for ix in ids.split(1024):
        rgb,lang,state,robot,y,stop = [v[ix] for v in data[:6]]
        pred,logits = model(rgb,lang,state,robot)
        errors = [pred[:,0]-y[:,0],pred-y,y[:,0]]
        for image,words in [(torch.full_like(rgb,128),lang),(rgb,torch.zeros_like(lang))]:
            errors.append(model(image,words,state,robot)[0][:,0]-y[:,0])
        totals += torch.stack([err.square().reshape(len(ix),-1).mean(1).sum() for err in errors])
        tp += int(((logits>=0)&(stop==1)).sum())
        fp += int(((logits>=0)&(stop==0)).sum())
        fn += int(((logits<0)&(stop==1)).sum())
    keys = ("action","chunk","mean_baseline","no_image","no_text")
    return dict(frames=len(ids),end_f1=2*tp/max(1,2*tp+fp+fn),**dict(zip(keys,(totals/len(ids)).sqrt().tolist())))


def train(root,out,epochs):
    torch.manual_seed(21)
    torch.set_num_threads(2)
    meta = json.loads((root/"manifest.json").read_text())
    if [m["name"] for m in meta]!=list(SOURCES):
        raise ValueError("invalid domain order")
    blocks,norms = zip(*(domain(root,m,i) for i,m in enumerate(meta)))
    data = [torch.from_numpy(np.concatenate(t)) for t in zip(*blocks)]
    del blocks
    train_ids,val,test = [torch.where(data[6]==i)[0] for i in range(3)]
    net = RobotPolicy()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    history = []
    best = float("inf")
    for epoch in range(1,epochs+1):
        for ix in train_ids[torch.randperm(len(train_ids))].split(512):
            rgb,lang,state,robot,y,stop = [v[ix] for v in data[:6]]
            pred,logits = net(rgb,lang,state,robot)
            loss = F.smooth_l1_loss(pred,y)+.03*F.binary_cross_entropy_with_logits(
                logits,stop,pos_weight=torch.tensor(60.))
            opt.zero_grad()
            loss.backward()
            opt.step()
        scores = evaluate(net,data,val)
        history.append(scores["chunk"])
        if scores["chunk"]<best:
            best,selected,weights = scores["chunk"],epoch,deepcopy(net.state_dict())
        print(epoch,scores["chunk"],flush=True)
    net.load_state_dict(weights)
    report = dict(source_sha256=digest(root/"manifest.json"),train_frames=len(train_ids),
                  selected=selected,validation_curve=history,validation=evaluate(net,data,val),
                  test=evaluate(net,data,test),unseen_instruction=evaluate(net,data,test[data[7][test]]),
                  domains={m["name"]:evaluate(net,data,test[data[3][test]==i]) for i,m in enumerate(meta)})
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/"robot.npz",**{k:v.numpy() for k,v in weights.items()})
    for i,m in enumerate(meta):
        with np.load(root/m["name"]/"signals.npz",allow_pickle=False) as data_file:
            norms[i].update(domain_id=i,state_dim=data_file["state"].shape[1])
    (out/"normalization.json").write_text(json.dumps(dict(zip(SOURCES,norms))))
    (out/"real.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=12)
    args = p.parse_args()
    train(args.root,args.out,args.epochs)
