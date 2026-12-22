"""Fit signed wrench, completion and persistence heads, then calibrate by mechanism."""
from copy import deepcopy
import json
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from .protocol_v41 import FOCUS,DATA,MINE,WEIGHTS
from .contact_v41 import Physics,SCALE,family


def transitions(ep):
    rows = ep["rows"]
    future = [[None]*len(ep["final"]) for _ in rows]+ep["tail"]
    for i,r in enumerate(rows):
        future[i][r["j"]] = r["after"]
    triggered = False
    for i,r in enumerate(rows):
        j = r["j"]
        end = i==len(rows)-1
        nxt = rows[min(i+1,len(rows)-1)]
        triggered |= r["forced"]
        window = [frame[j] for frame in future[i:i+5]]
        stable = -1 if None in window else int(all(window))
        complete = -1 if r["before"] is None else int(r["before"])
        reward = float(bool(r["after"]))-float(bool(r["before"]))
        if r["phase"] in ("lift","carry"):
            reward += .04*r["touch"]-.5*(r["grip"] and not r["touch"])
        if r["phase"] in ("place","release","retract") and stable>=0:
            reward += .05*stable-.08*(bool(r["after"]) and not stable)
        if triggered and r["touch"] and not r["grip"]:
            reward += .4
        if end:
            reward += 2. if ep["stable"] else -1.
        weight = 2. if family(ep["language"],r["op"])!="placement" else 1.
        yield (r["x"]+r["quat"],r["a"],r["wrench"]+[stable,complete],r["k"],reward,
               nxt["x"]+nxt["quat"],float(not (end or nxt["forced"])),
               float(not r["forced"])*(2 if triggered else 1),weight)


def threshold(examples):
    # Samples from a single class cannot identify a decision boundary.
    if len({y for _,y in examples})<2:
        return .35
    def cost(t):
        return sum((2 if y else 1) for p,y in examples if (p>=t)!=y)+abs(t-.35)
    return min([i/100 for i in range(10,81,5)],key=cost)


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


def references():
    # Teacher observations are auxiliary recognition labels only. No Q targets.
    from .train_v38 import dataset as teachers
    from .models_v38 import state
    for _,data in teachers():
        language = data["language"]
        if not any(word in language for word in ("drawer","turn on","microwave")):
            continue
        for ep in data["episodes"]:
            for j,g in enumerate(ep["goals"]):
                previous = None
                for r in ep["rows"]+ep["post"]:
                    if r["j"]!=j or r["complete"] is None:
                        continue
                    p = np.array(r["p"])
                    x = state(p,p if previous is None else previous,np.array(g["center"]),
                              np.array(g["dest"]),np.array(r["pos"]),r["phase"],g["op"])
                    previous = p
                    yield ep["stream"],family(language,g["op"]),np.r_[x,p[3:7]],float(r["complete"])


def main():
    torch.manual_seed(410)
    torch.set_num_threads(1)
    episodes = list(dataset())
    train = [e for e in episodes if e["stream"]!=MINE[-1]]
    val = [e for e in episodes if e["stream"]==MINE[-1]]
    x,a,y,k,r,nxt,alive,w,special = tensors(train)
    model = Physics()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.002))
    refs = list(references())
    aux = [v for v in refs if v[0]==381]
    ax = x.new_tensor(np.array([v[2] for v in aux]))
    ay = x.new_tensor([v[3] for v in aux])
    target = deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0015)
    for epoch in range(32):
        for b in torch.randperm(len(x)).split(256):
            pred = model(x[b],a[b])
            residual = F.smooth_l1_loss(pred[:,:6],(y[b,:6]/x.new_tensor(SCALE)).clamp(-12,12),
                                        reduction="none").mean(1)
            labels = y[b,6:]
            bce = F.binary_cross_entropy_with_logits(pred[:,6:],labels.clamp_min(0),
                                                       pos_weight=x.new_tensor([2.,2.]),reduction="none")
            physical = ((residual+(bce*(labels>=0)).sum(1))*special[b]).mean()
            with torch.no_grad():
                best = model.values(nxt[b]).argmax(1,keepdim=True)
                future = target.values(nxt[b]).gather(1,best).flatten()
                goal = r[b]+.98*alive[b]*future
            q = model.values(x[b])
            selected = q.gather(1,k[b,None].long()).flatten()
            td = F.smooth_l1_loss(selected,goal,reduction="none")
            conservative = q.logsumexp(1)-selected
            loss = physical+((td+.018*conservative)*w[b]*special[b]).mean()
            h = torch.randint(len(aux),(64,))
            done = model.done(model.features(model.norm(ax[h]))).flatten()
            loss += .4*F.binary_cross_entropy_with_logits(done,ay[h],pos_weight=x.new_tensor(3.))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        if epoch%2:
            target.load_state_dict(model.state_dict())
    vx,va,vy,*_ = tensors(val)
    groups = defaultdict(list)
    with torch.no_grad():
        pred = model(vx,va)
        err = pred[:,:6]*x.new_tensor(SCALE)-vy[:,:6]
        for row,(ep,r) in enumerate((ep,r) for ep in val for r in ep["rows"]):
            name = family(ep["language"],r["op"])
            group = groups[name]
            if r["before"] is not None:
                score = .65*float(pred[row,7].sigmoid())+.35*r["verdict"]
                group.append((score,r["before"]))
        from .uncertainty_v39 import load39
        prior = load39()[0]
        held = [v for v in refs if v[0]!=381]
        hx = x.new_tensor(np.array([v[2] for v in held]))
        old = prior.verify(prior.encode(hx[:,:-4])).flatten().sigmoid()
        new = model.done(model.features(model.norm(hx))).flatten().sigmoid()
        for (_,name,_,label),score in zip(held,.65*new+.35*old):
            groups[name].append((float(score),bool(label)))
        thresholds = {k:threshold(v) for k,v in groups.items()}
        stats = dict(aux_train=len(aux),aux_cal=len(held),episodes=len(train),frames=len(x),validation=len(vx),
                     failures=sum(not ep["stable"] for ep in train),
                     counts={k:[len(v),sum(y for _,y in v)] for k,v in groups.items()},
                     force=float(err[:,:3].norm(dim=1).mean()),torque=float(err[:,3:].norm(dim=1).mean()))
    torch.save(dict(state=model.state_dict(),stats=stats,thresholds=thresholds),WEIGHTS)
    print(stats,thresholds)


if __name__=="__main__":
    main()
