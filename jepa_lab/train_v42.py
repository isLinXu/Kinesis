"""Trajectory-resampled conservative double Q learning with slip and recontact rewards."""
from copy import deepcopy
import json
import numpy as np
import torch
import torch.nn.functional as F
from .protocol_v42 import FOCUS,DATA,MINE,WEIGHTS
from .contact_v42 import Skill,predict
from .train_v41 import transitions


def dataset():
    for suite,tasks in FOCUS.items():
        for tid in tasks:
            p = DATA/f"{suite}_{tid}.json"
            starts = json.loads(p.read_text())["episodes"]
            episodes = json.loads((DATA/"mined"/p.name).read_text())
            if [(r["stream"],r["sha"]) for r in episodes]!=[(r["stream"],r["sha"]) for r in starts[:-1]]:
                raise ValueError("Transition split changed")
            yield from episodes


def samples(ep):
    held = dropped = False
    for row,(x,a,y,k,r,n,alive,w,priority) in zip(ep["rows"],transitions(ep),strict=True):
        l,h,u,v = row["tips"]
        if row["phase"] in ("lift","carry"):
            if held and max(l,h)<.05:
                dropped = True
                r -= .35
            if dropped and min(l,h)>.1 and not held:
                r += .6
            held = min(l,h)>.1
            r -= .04*(max(u,v)>.03)
        else:
            held = False
        if row["phase"] in ("release","place","retract") and y[6]>=0:
            r += .12*(y[6]-float(bool(row["after"])))
        yield x,a,[np.log1p(l),np.log1p(h),u>.03,v>.03,y[6]],k,r,n,alive,w*priority*(1+dropped)


def tensors(episodes):
    return [torch.tensor(np.asarray(v),dtype=torch.float32) for v in
            zip(*(s for e in episodes for s in samples(e)))]


def fit(train,seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x,a,y,k,r,n,alive,w = tensors(train+[train[i] for i in rng.integers(len(train),size=len(train)//2)])
    net = Skill()
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp_min(.002))
    target = deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(),lr=.0015)
    for epoch in range(30):
        for b in torch.randperm(len(x)).split(384):
            pred = net(x[b],a[b])
            loads = F.smooth_l1_loss(pred[:,:2],y[b,:2])
            z = y[b,2:]
            flags = F.binary_cross_entropy_with_logits(pred[:,2:],z.clamp_min(0),reduction="none")
            with torch.no_grad():
                best = net.values(n[b]).argmax(1,keepdim=True)
                goal = r[b]+.98*alive[b]*target.values(n[b]).gather(1,best).flatten()
            q = net.values(x[b])
            chosen = q.gather(1,k[b,None].long()).flatten()
            td = F.smooth_l1_loss(chosen,goal,reduction="none")
            loss = loads+(flags*(z>=0)).mean()+((td+.02*(q.logsumexp(1)-chosen))*w[b]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        if epoch%2:
            target.load_state_dict(net.state_dict())
    return net.eval()


def main():
    torch.set_num_threads(1)
    episodes = list(dataset())
    train = [e for e in episodes if e["stream"] in MINE[:-1]]
    x,a,y,*_ = tensors([e for e in episodes if e["stream"]==MINE[-1]])
    models = [fit(train,i) for i in (420,421,422)]
    with torch.no_grad():
        pred = predict(models,x,a)
        stats = dict(train=len(train),frames=sum(len(e["rows"]) for e in train),validation=len(x),
                     mae=(pred[:,:2]-y[:,:2].expm1()).abs().mean(0).tolist(),
                     brier=(pred[:,2:4]-y[:,2:4]).square().mean(0).tolist(),
                     slip=y[:,2:4].sum(0).tolist())
    print(stats)
    torch.save(dict(models=[m.state_dict() for m in models],stats=stats),WEIGHTS)


if __name__=="__main__":
    main()
