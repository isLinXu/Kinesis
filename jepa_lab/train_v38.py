"""Fit dynamics and stage classifiers and extract successful local motion primitives."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from .models_v38 import World, state, phase_name, FAILURES
from .protocol_v38 import TRAIN,STREAMS,DATA,WEIGHTS,HOLDOUT,BLIND
from .train_v34 import pack


def label(row,goal,carried):
    if row["complete"]:
        return 5
    phase = phase_name(row["phase"])
    if goal["op"] in ("open","close","turnon","push"):
        return 4 if phase in ("push","swing","rotate","pull") and not goal["final"] else 0
    if phase in ("release","retract") and not goal["final"]:
        return 3
    if phase in ("carry","lift","place") and not row["touch"][0]:
        return 2 if carried else 1
    return 0


def samples(ep):
    for j,g in enumerate(ep["goals"]):
        rows = [r for r in ep["rows"] if r["j"]==j]
        src,dst = np.array(g["center"]),np.array(g["dest"])
        carried = False
        for t,r in enumerate(rows[:-1]):
            p,prev = np.array(r["p"]),np.array(rows[max(0,t-1)]["p"])
            pos = np.array(r["pos"])
            x = state(p,prev,src,dst,pos,r["phase"],g["op"])
            next_p = np.array(rows[t+1]["p"])
            d = np.r_[next_p[:3]-p[:3],np.array(rows[t+1]["pos"])-pos,
                      abs(next_p[7]-next_p[8])-abs(p[7]-p[8])]
            yield x,r["a"],d/.01,float(bool(r["complete"])),label(r,g,carried)
            carried |= bool(r["touch"][0] and phase_name(r["phase"]) in ("lift","carry"))


def primitive(episodes,j):
    candidates = []
    for e in episodes:
        if j>=len(e["goals"]):
            continue
        g = e["goals"][j]
        rows = [r for r in e["rows"] if r["j"]==j]
        if not rows or (e["stream"]==383 and j==0):
            continue
        quality = (int(bool(g["final"])),sum(bool(y["final"]) for y in e["goals"]),-len(rows))
        candidates.append((quality,g,rows))
    if not candidates:
        return None
    _,g,rows = max(candidates,key=lambda c:c[0])
    phases = [phase_name(r["phase"]) for r in rows]
    # Each sample retains an object-relative reference, a twist and a gripper command.
    q = np.array([r["p"] for r in rows])
    actions = np.array([r["a"] for r in rows])
    src,dst = np.array(g["center"]),np.array(g["dest"])
    weight = np.zeros(len(rows))
    if g["op"] in ("on","in"):
        if "carry" in phases:
            first = phases.index("carry")
            end = next((t for t in range(first,len(rows)) if phases[t]!="carry"),len(rows)-1)
            weight[first:] = np.clip(np.arange(len(rows)-first)/max(end-first,1),0,1)
    ref = q[:,:3]-src-weight[:,None]*(dst-src)
    return dict(ref=ref,weight=weight,quat=q[:,3:7],action=actions,phase=phases,
                success=bool(g["final"]),op=g["op"])


def dataset():
    for suite,ids in TRAIN.items():
        for tid in ids:
            data = json.loads((DATA/f"{suite}_{tid}.json").read_text())
            if tid in HOLDOUT[suite] or [e["stream"] for e in data["episodes"]]!=list(STREAMS):
                raise ValueError("Invalid training split")
            post = json.loads((DATA/"post"/f"{suite}_{tid}.json").read_text())
            for ep,extra in zip(data["episodes"],post,strict=True):
                if ep["sha"]!=extra["sha"]:
                    raise ValueError("Post trajectory mismatch")
                ep["post"] = extra["rows"]
            yield suite,data


def fit(rows,epochs):
    torch.manual_seed(380)
    net = World()
    x,a,d,v,y = [torch.tensor(np.array(k),dtype=torch.float32) for k in zip(*rows)]
    y = y.long()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(.002))
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    weights = (len(y)/torch.bincount(y,minlength=6).float().clamp_min(1)).sqrt().clamp_max(8)
    for epoch in range(epochs):
        for b in torch.randperm(len(x)).split(256):
            move,done,kind = net(x[b],a[b])
            loss = 3*F.smooth_l1_loss(move,d[b].clamp(-4,4))
            loss += F.binary_cross_entropy_with_logits(done,v[b],pos_weight=torch.tensor(3.))
            loss += F.cross_entropy(kind,y[b],weight=weights)
            opt.zero_grad()
            loss.backward()
            opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Diverged")
    return net.eval()


def main():
    torch.set_num_threads(1)
    train,test,skills = [],[],{}
    for suite,data in dataset():
        episodes = data["episodes"]
        for e in episodes:
            partition = test if e["stream"]==382 else train
            partition.extend(samples(e))
            partition.extend(samples(dict(e,rows=e["post"])))
        if suite in ("libero_10","libero_goal"):
            skills[data["language"]] = [primitive(episodes,j) for j in range(len(episodes[0]["goals"]))]
    # Share the successful knob-turn motion across layouts, registered to its visual anchor.
    stove = skills["turn on the stove"][0]
    for plans in skills.values():
        for j,plan in enumerate(plans):
            if plan and plan["op"]=="turnon" and not plan["success"] and stove["success"]:
                plans[j] = stove
    net = fit(train,30)
    with torch.no_grad():
        x,a,d,v,y = [torch.tensor(np.array(k),dtype=torch.float32) for k in zip(*test)]
        pred,done,cls = net(x,a)
        stats = dict(windows=len(train)+len(test),validation=len(test),positive=int(v.sum()),
            brier=float((done.sigmoid()-v).square().mean()),accuracy=float((cls.argmax(1)==y).float().mean()),
            ee_mm=float(torch.linalg.vector_norm(pred[:,:3]-d[:,:3],dim=1).mean()*10),
            static_mm=float(torch.linalg.vector_norm(d[:,:3],dim=1).mean()*10),
            counts={k:sum(r[-1]==i for r in train+test) for i,k in enumerate(FAILURES)})
    final = fit(train+test,40)
    torch.save(dict(net=final.state_dict(),skills=pack(skills),stats=stats),WEIGHTS)
    print(stats)


if __name__=="__main__":
    main()
