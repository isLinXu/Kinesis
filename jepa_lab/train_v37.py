"""Aggregate on-policy failures with privileged geometric relabeling across rounds."""
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
from .protocol_v33 import digest
from .protocol_v37 import DATA, TASKS, ROUNDS, BLIND, DEV, HOLDOUT, checkpoint
from .net_v37 import Dynamics


def records(round_id):
    for r in range(1,round_id+1):
        for s,ids in TASKS.items():
            for i in ids:
                data = json.loads((DATA/f"r{r}_{s}_{i}.json").read_text())
                if i in HOLDOUT[s] or data["parent"]!=(digest(checkpoint(1)) if r==2 else None):
                    raise ValueError("Data provenance")
                if [e["init"] for e in data["rows"]]!=list(ROUNDS[r-1]):
                    raise ValueError("Training split mismatch")
                for ep in data["rows"]:
                    if ep["init"] in (*BLIND,DEV):
                        raise ValueError("Forbidden state")
                    yield from ep["rows"]


def train(round_id):
    torch.manual_seed(370+round_id)
    torch.set_num_threads(2)
    rows = list(records(round_id))
    def tensor(vals):
        return torch.tensor(vals,dtype=torch.float32)
    x = tensor([r["x"] for r in rows])
    pose = tensor([r["pose"] for r in rows])/tensor([.08]*3+[.5]*3)
    physical = tensor([[*r["contact"],float(bool(r["done"])),r["gap"]/.08] for r in rows])
    valid = tensor([r["done"] is not None for r in rows])
    stable = tensor([r["stable"] for r in rows])
    release = tensor([r["phase"] in ("place","release","retract") for r in rows])*valid
    target = tensor([r["offset"] for r in rows]).clamp(-.04,.04)/.04
    correct = tensor([r["phase"] in ("approach","descend","close","retry","lift") for r in rows])
    weight = tensor([5 if r["failed"] else 1 for r in rows])
    model = Dynamics(x.size(1))
    model.mu.copy_(x.mean(0))
    model.sigma.copy_(x.std(0).clamp_min(.001))
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    bce = F.binary_cross_entropy_with_logits
    for epoch in range(38):
        for idx in torch.randperm(len(rows)).split(256):
            p,q,y,c = model(x[idx])
            cls = bce(q[:,:3],physical[idx,:3],pos_weight=tensor([1.5,1,2]),reduction="none")
            cls[:,2] *= valid[idx]
            loss = cls.mean()+.4*F.smooth_l1_loss(q[:,3],physical[idx,3])
            loss += F.smooth_l1_loss(p,pose[idx].clamp(-5,5))
            loss += (bce(y.flatten(),stable[idx],reduction="none")*release[idx]).mean()*3
            loss += ((c-target[idx]).square().mean(1)*correct[idx]*weight[idx]).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2)
            opt.step()
    stats = dict(round=round_id,rows=len(rows),episodes=40*round_id,
                 failed_correction_frames=int(((weight>1)*correct).sum()),
                 contacts=physical[:,:3].sum(0).int().tolist(),release_frames=int(release.sum()),
                 positive_release_frames=int((stable*release).sum()))
    if not all(stats["contacts"]) or not torch.isfinite(loss):
        raise RuntimeError(stats)
    torch.save(dict(stats=stats,net=model.state_dict()),checkpoint(round_id))
    print(stats)


if __name__=="__main__":
    train(int(sys.argv[1]))
