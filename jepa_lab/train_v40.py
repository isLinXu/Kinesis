"""Offline conservative Q-learning with episode failures and measured force targets."""
from copy import deepcopy
import json
import numpy as np
import torch
import torch.nn.functional as F
from .protocol_v40 import FOCUS,DATA,MINE,WEIGHTS
from .contact_v40 import Contact


def reward(row,terminal,stable):
    progress = int(bool(row["after"]))-int(bool(row["before"]))
    transport = row["phase"] in ("lift","carry")
    drop = transport and row["grip"] and not row["touch"]
    return (progress+.025*transport*row["touch"]-.4*drop-.002*max(0,min(row["force"],100)-45)
            +terminal*(2. if stable else -1.))


def transitions(ep):
    rows = ep["rows"]
    for i,r in enumerate(rows):
        end = i==len(rows)-1
        # Gripper overrides supervise contact, but are not agent decisions.
        next_row = rows[min(i+1,len(rows)-1)]
        stop = end or next_row["forced"]
        yield (r["x"],r["a"],[np.log1p(r["force"]),r["touch"],r["support"],
                               float(bool(ep["final"][r["j"]]))],r["k"],
               reward(r,end,ep["stable"]),next_row["x"],float(not stop),
               float(not r["forced"])*(1. if ep["stable"] else 1.5))


def dataset():
    for s,ids in FOCUS.items():
        for i in ids:
            path = DATA/f"{s}_{i}.json"
            source = json.loads(path.read_text())["episodes"]
            episodes = json.loads((DATA/"mined"/path.name).read_text())
            if [(e["stream"],e["sha"]) for e in episodes]!=[(e["stream"],e["sha"]) for e in source
                                                            if e["stream"] in MINE]:
                raise ValueError("Unrecognized intervention trajectory")
            yield from episodes


def tensors(episodes):
    return [torch.tensor(np.asarray(v),dtype=torch.float32) for v in
            zip(*(t for e in episodes for t in transitions(e)))]


def main():
    torch.manual_seed(400)
    torch.set_num_threads(1)
    episodes = list(dataset())
    train = [e for e in episodes if e["stream"]!=MINE[-1]]
    val = [e for e in episodes if e["stream"]==MINE[-1]]
    x,a,y,k,r,nxt,alive,w = tensors(train)
    model = Contact()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.002))
    target = deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015)
    for epoch in range(32):
        for b in torch.randperm(len(x)).split(256):
            pred = model(x[b],a[b])
            force = F.smooth_l1_loss(pred[:,0],y[b,0])
            binary = F.binary_cross_entropy_with_logits(pred[:,1:],y[b,1:])
            with torch.no_grad():
                best = model.values(nxt[b]).argmax(1,keepdim=True)
                future = target.values(nxt[b]).gather(1,best).flatten()
                goal = r[b]+.98*alive[b]*future
            q = model.values(x[b])
            selected = q.gather(1,k[b,None].long()).flatten()
            td = F.smooth_l1_loss(selected,goal,reduction="none")
            conservative = q.logsumexp(1)-selected
            loss = force+binary+((td+.018*conservative)*w[b]).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        if epoch%2:
            target.load_state_dict(model.state_dict())
    vx,va,vy,*_ = tensors(val)
    with torch.no_grad():
        pred = model(vx,va)
        true = vy[:,0].expm1()
        error = (pred[:,0].clamp(0,7).expm1()-true).abs()
        stats = dict(episodes=len(train),failures=sum(not e["stable"] for e in train),
                     frames=len(x),validation=len(vx),mae_N=float(error.mean()),
                     loaded_mae_N=float(error[true>1].mean()),zero_mae_N=float(true.mean()))
    torch.save(dict(state=model.state_dict(),stats=stats),WEIGHTS)
    print(stats)


if __name__=="__main__":
    main()
