"""Fit a single differentiable action policy. Teacher TCP labels are loss-only."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.direct_vla import DirectPolicy, pixels, tokens, destination_context
from rua.interaction_data import read
from benchmarks.collect_phase20 import spec


def records(root):
    manifest = json.loads((root/"manifest.json").read_text())
    if (manifest["source"], manifest["version"]) != ("mujoco",15):
        raise ValueError("unexpected provenance")
    for i, r in enumerate(manifest["episodes"]):
        seed, split, text, fault = spec(i)
        if (r["seed"],r["split"],r["program"],r["fault"]) != (seed, split, text, fault):
            raise ValueError("invalid split")
        if r["file"] is None and r["steps"] == 0 and not r["success"]:
            continue
        path = root/f"{seed}.npz"
        if r["file"] != path.name or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError("recording checksum")
        a = read(path)
        if (int(a["session"])!=seed or a["scene_version"]!=15 or str(a["program"])!=text
                or str(a["fault"])!=(fault or "") or bool(a["success"])!=r["success"]
                or len(a["time"])!=r["steps"] or len(a["rgb"])!=r["frames"]
                or str(a["reason"])!=r["reason"]):
            raise ValueError("episode mismatch")
        yield split, a


def segments(a):
    starts = np.flatnonzero((a["stage"]==0) & (np.roll(a["stage"],1)!=0))
    for start, end in zip(starts, [*starts[1:], len(a["stage"])]):
        sel = slice(start,end)
        if a["failed"][sel].any() or set(a["stage"][sel]) != set(range(10)):
            continue
        fid = a["frame"][start]
        yield (pixels(a["rgb"][fid], a["depth"][fid]), tokens(str(a["language"][start])),
               a["state"][sel,:11], a["stage"][sel], a["state"][sel,11:], a["action"][sel].astype("f"))


def batch(rows):
    if not rows:
        raise ValueError("empty split")
    pts, text, state, stage, label, action = zip(*rows)
    index = np.repeat(np.arange(len(pts)), list(map(len,state)))
    return tuple(torch.from_numpy(x) for x in (np.stack(pts), np.array(text), index,
                 *map(np.concatenate, (state, stage, label, action))))


def bootstrap(net, b):
    pts, text, index, state, phase, label, _ = b
    center = net.encode(pts, text[:,0])[0][index]
    context = destination_context(phase,text[index,1])
    for i in range(10):
        for j in (range(5) if 4<=i<=7 else [4]):
            mask = (phase==i)&(context==j)
            if not mask.any():
                raise ValueError("missing phase or intent")
            x, y = center[mask], label[mask]
            dx = x-x.mean(0)
            variance = dx.square().sum()
            if variance<1e-4:
                raise ValueError("insufficient variation in source positions")
            w = ((y[:,:2]-y[:,:2].mean(0))*dx).sum()/variance
            net.source[i,j] = w
            net.bias[i,j] = y.mean(0)-F.pad(w*x.mean(0),(0,1))


def metrics(net, b):
    move, grip, latent = net(*b[:5])
    goal, act = b[-2:]
    return dict(skills=len(b[0]), steps=len(act),
                action_rmse_mm=float((move-act[:,:3]).square().mean().sqrt()*1000),
                waypoint_rmse_mm=float((latent-goal).square().mean().sqrt()*1000),
                grip_accuracy=float((grip.argmax(1)==act[:,3]+1).float().mean()))


def sample(root, capacity):
    """Reservoir sampling bounds resident trajectory data independently per split."""
    pools = {s:[] for s in ("train","validation","test")}
    counts = dict.fromkeys(pools,0)
    rngs = {s:np.random.default_rng(20+i) for i,s in enumerate(pools)}
    for split,a in records(root):
        if not a["success"]:
            continue
        for segment in segments(a):
            counts[split] += 1
            pool = pools[split]
            if len(pool)<capacity:
                pool.append(segment)
            else:
                index = int(rngs[split].integers(counts[split]))
                if index<capacity:
                    pool[index] = segment
    return pools, counts


def train(root, out, epochs, capacity=2048):
    if epochs<1 or capacity<1:
        raise ValueError("epochs and capacity must be positive")
    torch.manual_seed(20)
    torch.set_num_threads(1)
    splits, counts = sample(root,capacity)
    train_set, val, test = map(batch, splits.values())
    net = DirectPolicy()
    with torch.no_grad():
        bootstrap(net, train_set)
    opt = torch.optim.Adam([
        {"params": [net.source, net.bias], "lr":.0003},
        {"params": [net.query, net.gain], "lr":.002},
        {"params": net.grip.parameters(), "lr":.06},
        {"params": net.shape.parameters(), "lr":.008}])
    best = float("inf")
    for epoch in range(epochs):
        pts, text, idx, state, phase, label, act = train_set
        subset = torch.randint(len(idx), (4096,))
        delta, grip, latent = net(pts,text,idx[subset],state[subset],phase[subset])
        target = act[subset]
        loss = (F.mse_loss(delta*1000,target[:,:3]*1000)
                + .4*F.mse_loss(latent*1000,label[subset]*1000)
                + F.cross_entropy(grip,target[:,3].long()+1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (epoch+1)%10==0 or epoch+1==epochs:
            with torch.no_grad():
                score = metrics(net,val)
                cost = score["action_rmse_mm"]+100*(1-score["grip_accuracy"])
                if cost < best:
                    best, selected, checkpoint = cost, epoch+1, deepcopy(net.state_dict())
    net.load_state_dict(checkpoint)
    with torch.no_grad():
        report = dict(epoch=selected, source="mujoco", available_skills=counts,
                      corpus_sha256=hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest(), train=metrics(net,train_set),
                      validation=metrics(net,val), test=metrics(net,test))
        shuffled = test[1].clone()
        shuffled[:,0] = (shuffled[:,0]+1)%3
        report["wrong_color"] = metrics(net,(test[0],shuffled,*test[2:]))
        report["shuffled_view"] = metrics(net,(test[0].roll(1,0),*test[1:]))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out/"direct.npz", **{k:v.numpy() for k,v in checkpoint.items()})
    (out/"fit.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("corpus",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--epochs",type=int,default=300)
    p.add_argument("--capacity",type=int,default=2048)
    args = p.parse_args()
    train(args.corpus,args.out,args.epochs,args.capacity)
