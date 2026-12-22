"""Leave each source out. Training never uses target-domain normalization."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase21 import domain
from benchmarks.train_phase23 import measured
from benchmarks.adapt_phase25 import metrics
from rua.aligned_vla import poses,relative,SCALE


def load(root,m,i):
    name = m["name"]
    data,_ = domain(root,m,i)
    with np.load(root/name/"signals.npz") as f:
        x,ids = f["state"],f["episode"]
    (y,ok),_ = measured(name,x,ids,m["fps"])
    valid = np.any(x!=0,axis=1)
    if name=="austin_buds_dataset":
        valid &= np.any(x[:,8:]!=0,axis=1)
    velocity = np.zeros_like(y)
    j = np.flatnonzero(valid[1:]&valid[:-1]&(ids[1:]==ids[:-1]))+1
    velocity[j] = -relative(*poses(name,x[j]),*poses(name,x[j-1]))*(.2*m["fps"])/SCALE
    support = np.unique(ids[ok&(data[6]==0)])
    rng = np.random.default_rng(2800+i)
    rng.shuffle(support)
    donor = np.flatnonzero(ok&(data[6]==0))
    donor = rng.choice(donor,min(len(donor),4096),replace=False)
    use = np.flatnonzero(ok&((data[6]==2)|((data[6]==0)&np.isin(ids,support[:10]))))
    if set(ids[data[6]==2])&set(support):
        raise ValueError("episode overlap")
    def batch(j):
        image = data[0][j].astype("f")/127.5-1
        obs = np.c_[velocity[j].clip(-5,5),image,data[1][j]]
        return torch.from_numpy(obs).float(),torch.from_numpy(y[j]).float()
    return batch(donor),batch(use),ids[use],support[:10],data[6][use]==2


def network():
    return nn.Sequential(nn.Linear(646,64),nn.SiLU(),nn.Linear(64,6))


def adapt(h,base,y,mask):
    a = h[mask]
    return torch.linalg.solve(a.T@a+32*torch.eye(13),a.T@(y[mask]-base[mask]))


def choose(h,base,y,ids,support):
    # No labelled examples for zero shot. One episode cannot be held out
    # while fitting a residual, so use the raw adapted head for one shot.
    if len(support)<2:
        return 0
    error = torch.zeros(4)
    for held in support:
        val = ids==held
        fit = np.isin(ids,support)&~val
        pred = base[val]+h[val]@adapt(h,base,y,fit)
        options = torch.stack([pred,h[val,:6],torch.zeros_like(pred),base[val]])
        error += (options-y[val]).norm(dim=2).mean(1)
    return int(error.argmin())


def evaluate(root,out):
    torch.set_num_threads(1)
    records = json.loads((root/"manifest.json").read_text())
    groups = {m["name"]:load(root,m,i) for i,m in enumerate(records)}
    results = {}
    weights = {}
    for name,(_,target,ids,support,test) in groups.items():
        donors = [k for k in groups if k!=name]
        torch.manual_seed(2811)
        net = network()
        opt = torch.optim.AdamW(net.parameters(),lr=.002)
        for _ in range(500):
            loss = 0
            for key in donors:
                x,y = groups[key][0]
                j = torch.randint(len(x),(128,))
                loss += nn.functional.smooth_l1_loss(net(x[j]),y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        x,y = target
        with torch.no_grad():
            base = net(x)
            h = torch.cat([x[:,:6],base,torch.ones(len(x),1)],1)
            record = dict(donors=donors,test_ids=np.unique(ids[test]).tolist(),support=support.tolist(),
                          count=int(test.sum()),still=metrics(torch.zeros_like(y[test]),y[test]),
                          velocity=metrics(x[test,:6],y[test]),scores={},routed={})
            models = {}
            for n in (0,1,5,10):
                mask = np.isin(ids,support[:n])
                if (mask&test).any() or len(set(ids[mask]))!=n:
                    raise ValueError("invalid support set")
                w = adapt(h,base,y,mask)
                choice = choose(h,base,y,ids,support[:n])
                prediction = base[test]+h[test]@w
                record["scores"][n] = metrics(prediction,y[test])
                selected = [prediction,h[test,:6],torch.zeros_like(prediction),base[test]][choice]
                record["routed"][n] = dict(choice=choice,**metrics(selected,y[test]))
                models[n] = dict(weights=w,choice=choice)
            results[name] = record
            weights[name] = dict(policy=net.state_dict(),adapters=models)
            print(name,record["scores"],flush=True)
    torch.save(weights,out/"transfer.pt")
    (out/"transfer.json").write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
