"""Shared nonlinear features for paired advantage and the probability of harm."""
import json
import numpy as np
import torch
from torch import nn
from . import protocol_v45 as parent,protocol_v46 as protocol
from .train_v43 import reward
from .train_v45 import load45
from .evidence_v45 import assess
from .review_v46 import Review,predict


def collect(spec,streams,natural=False):
    contact = load45()
    examples = []
    rejected = 0
    folder = spec.DATA/("natural" if natural else "mined")
    jobs = spec.TARGETS if natural else [(s,i) for s,ids in spec.FOCUS.items() for i in ids]
    for s,i in jobs:
        name = f"{s}_{i}.json"
        rows = json.loads((folder/name).read_text())
        origin = folder/("source_"+name) if natural else spec.DATA/name
        expected = json.loads(origin.read_text())["episodes"]
        assert [(r["sha"],r["stream"]) for r in rows]==[(r["sha"],r["stream"]) for r in expected if r["stream"]!=spec.DEV]
        for row in rows:
            a,h = row["recover"],row["hold"]
            if row["stream"] not in streams or not a:
                continue
            if a["event"]!=h["event"] or a["trigger"]!=h["trigger"]:
                rejected += 1
                continue
            review = Review()
            prev = None
            for t,j,phase,x,held,lost,*_ in h["samples"]:
                if prev!=(t-1,j):
                    review = Review()
                prev = (t,j)
                frame = np.asarray(x)
                stage,features = review.observe(frame,assess(contact,frame)[0])
                if t==a["event"][0]:
                    delta = reward(a,j)-reward(h,j)
                    examples.append((features,delta,int(delta<-.05),natural,held,lost,stage))
                    break
            else:
                raise ValueError("Missing alarm frame")
    return examples,rejected


def load46():
    return json.loads(protocol.WEIGHTS.read_text())["model"]


def train():
    torch.manual_seed(460)
    torch.set_num_threads(1)
    rows = []
    excluded = 0
    for spec in (parent,protocol):
        for natural in (False,True):
            batch,n = collect(spec,spec.NATURAL if natural else spec.MINE[:-2],natural)
            rows.extend(batch)
            excluded += n
    cal,c = collect(protocol,[protocol.MINE[-2]])
    test,v = collect(protocol,[protocol.MINE[-1]])
    x = np.stack([r[0] for r in rows])
    mean,scale = x.mean(0),x.std(0).clip(.001)
    data = torch.tensor(np.clip((x-mean)/scale,-4,4),dtype=torch.float32)
    y = torch.tensor([r[1:3] for r in rows],dtype=torch.float32)
    weights = torch.tensor([2. if natural and lost else 1. for _,_,_,natural,held,lost,_ in rows])
    net = nn.Sequential(nn.Linear(data.shape[1],12),nn.Tanh(),nn.Linear(12,2))
    optim = torch.optim.AdamW(net.parameters(),lr=.009,weight_decay=.07)
    for _ in range(65):
        output = net(data)
        losses = (output[:,0]-y[:,0])**2+.35*nn.functional.binary_cross_entropy_with_logits(
            output[:,1],y[:,1],reduction="none")
        optim.zero_grad()
        (weights*losses).mean().backward()
        optim.step()
    model = dict(mean=mean.tolist(),scale=scale.tolist(),layers=[
        [m.weight.tolist(),m.bias.tolist()] for m in (net[0],net[2])],offset=0.,shift=0.)
    residual = np.array([np.array([d,h])-predict(model,x) for x,d,h,*_ in cal]).sum(0)/(len(cal)+15)
    model.update(offset=float(residual[0]),shift=float(4*residual[1]))
    def score(batch):
        y = np.array([r[1:3] for r in batch])
        pred = np.array([predict(model,r[0]) for r in batch])
        return dict(n=len(batch),harm=int(y[:,1].sum()),positive=int((y[:,0]>0).sum()),
                    natural=sum(int(r[3] and r[5]) for r in batch),loss=sum(int(r[5]) for r in batch),
                    hard_negative=sum(int(r[4] and r[2]) for r in batch),
                    mse_brier=((pred-y)**2).mean(0).tolist(),zero_constant=[float(np.mean(y[:,0]**2)),float(np.var(y[:,1]))])
    stats = dict(train=score(rows),calibration=score(cal),validation=score(test),rejected=[excluded,c,v])
    protocol.WEIGHTS.write_text(json.dumps(dict(model=model,stats=stats),allow_nan=False))
    print(stats)


if __name__=="__main__":
    train()
