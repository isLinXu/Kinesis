"""Fit heatmaps on training prompts and a regularized physical-release predictor."""
import json
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from .protocol_v36 import (DATA, MODEL, FOLDER, SUITES, HOLDOUT, TRAIN, BLIND, DEV, RELEASE)
from .spatial_v36 import NAMES, encoder, noun, project, risk_features, probability
from .train_v34 import pack


def fit_risk(rows):
    x = np.stack([risk_features(r["p"],r["dest"],r["offset"],r["language"]) for r in rows])
    y = np.array([all(r["post"][5:]) for r in rows],float)
    mean,std = x.mean(0),x.std(0).clip(.001)
    design = np.c_[((x-mean)/std).clip(-4,4),np.ones(len(x))]
    def objective(w):
        logits = design@w
        return (np.logaddexp(0,logits).sum()-y@logits+2*w[:-1]@w[:-1],
                design.T@(expit(logits)-y)+4*np.r_[w[:-1],0.])
    sol = minimize(objective,np.zeros(design.shape[1]),jac=True,method="L-BFGS-B")
    if not sol.success or len(set(y))!=2:
        raise ValueError("Release fit failed")
    return dict(mean=mean,std=std,weights=sol.x[:-1],bias=float(sol.x[-1]))


def releases():
    rows = []
    for s,ids in RELEASE.items():
        for i in ids:
            subset = json.loads((DATA/f"release_{s}_{i}.json").read_text())
            if i in HOLDOUT[s] or any(r["init"] not in TRAIN or len(r["post"])!=10 for r in subset):
                raise ValueError("Release split")
            rows.extend(subset)
    scores = []
    for language in sorted(set(r["language"] for r in rows)):
        train = [r for r in rows if r["language"]!=language]
        model = fit_risk(train)
        baseline = np.mean([all(r["post"][5:]) for r in train])
        for r in rows:
            if r["language"]==language:
                f = risk_features(r["p"],r["dest"],r["offset"],language)
                y = all(r["post"][5:])
                scores.append([(probability(model,f)-y)**2,(baseline-y)**2])
    print("release records, stable, grouped MSE vs prior",len(rows),
          sum(all(r["post"][5:]) for r in rows),np.mean(scores,0))
    return fit_risk(rows)


def samples():
    heights = {}
    yy,xx = np.mgrid[:64,:64]
    frames,targets = [],[]
    for s in SUITES:
        for i in range(10):
            if i in HOLDOUT[s]:
                continue
            raw = torch.load(FOLDER/f"{s}_{i}.pt",weights_only=False)
            labels = json.loads((DATA/f"{s}_{i}.json").read_text())
            if [r["init"] for r in raw["samples"]]!=list(TRAIN):
                raise ValueError("Training index mismatch")
            key = str(round(float(raw["cameras"][0]["origin"][2]),2))
            h = heights.setdefault(key,{})
            for row,objects in zip(raw["samples"],labels,strict=True):
                for cam,frame in zip(raw["cameras"],row["frames"]):
                    target = np.zeros((len(NAMES),64,64),np.float32)
                    for name,xyz in objects.items():
                        n = noun(name)
                        if n not in NAMES:
                            continue
                        h.setdefault(n,[]).append(xyz[2])
                        u,v = project(np.asarray(xyz),cam)/4
                        m = target[NAMES.index(n)]
                        np.maximum(m,np.exp(-((xx-u)**2+(yy-v)**2)/2.25),out=m)
                    frames.append(frame)
                    targets.append(torch.from_numpy(target))
    planes = {k:{n:float(np.median(z)) for n,z in d.items()} for k,d in heights.items()}
    return torch.stack(frames).permute(0,3,1,2),torch.stack(targets),planes


def train():
    x,y,planes = samples()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = encoder().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    net[-1].bias.data.fill_(-4.)
    for epoch in range(18):
        if epoch==14:
            opt.param_groups[0]["lr"] = .0006
        running = 0.
        for idx in torch.randperm(len(x)).split(24):
            a,b = x[idx].to(device).float()/255,y[idx].to(device)
            if torch.rand(())<.5:
                a,b = a.flip(-1),b.flip(-1)
            a = a*(.8+.4*torch.rand(len(idx),1,1,1,device=device))
            logits = net(a)
            loss = ((logits.sigmoid()-b).square()*(1+70*b)).sum()/len(idx)
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
        print(epoch,round(running,3))
    torch.save(dict(net=net.cpu().state_dict(),planes=planes),DATA/"heat.pt")


if __name__=="__main__":
    import sys
    torch.manual_seed(360)
    torch.set_num_threads(3)
    if set(TRAIN)&{DEV,*BLIND}:
        raise ValueError("Invalid split")
    if "heat" in sys.argv:
        train()
    else:
        blob = torch.load(DATA/"heat.pt",weights_only=True)
        blob["risk"] = pack(releases())
        torch.save(blob,MODEL)
