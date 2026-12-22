"""Paired native-command and SE(3) motion experiments. Validation-only transfer routing."""
from pathlib import Path
import json
import sys
import argparse
from copy import deepcopy
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.aligned_vla import Aligned,poses,target,SCALE
from rua.franka_kinematics import LINK_STATIC_TFS,T_WORLD_LINK0,T_LINK7_HAND,Q_HOME
from benchmarks.train_phase22 import simulation,records,DATA,domain,SOURCES,digest,tensors


def wrist(q):
    R = T_WORLD_LINK0[:3,:3]
    axis = np.tile(np.eye(3),(len(q),1,1))
    for link,a in zip(LINK_STATIC_TFS,q.T):
        axis[:,0,0] = axis[:,1,1] = np.cos(a)
        axis[:,1,0] = np.sin(a)
        axis[:,0,1] = -axis[:,1,0]
        R = R@link[:3,:3]@axis
    return R@T_LINK7_HAND[:3,:3]


def sim_motion():
    blocks = []
    for split,a in records(DATA/"corpus"):
        if not a["success"]:
            continue
        q = np.vstack([Q_HOME,a["joints"][:-1]])
        starts = np.flatnonzero((a["stage"]==0)&(np.roll(a["stage"],1)!=0))
        for start,end in zip(starts,[*starts[1:],len(a["time"])]):
            sl = slice(start,end)
            if not a["failed"][sl].any():
                blocks.append(target(a["state"][sl,:3],wrist(q[sl]),np.zeros(end-start),5))
    return [np.concatenate(t) for t in zip(*blocks)]


def measured(name,x,ids,fps):
    horizon = int(round(.2*fps))
    if horizon<=0 or abs(horizon/fps-.2)>1e-6:
        raise ValueError("unsupported period")
    missing = np.all(x==0,axis=1)
    if name=="austin_buds_dataset":
        missing |= np.all(x[:,8:]==0,axis=1)
    p = np.zeros((len(x),3))
    R = np.tile(np.eye(3),(len(x),1,1))
    p[~missing],R[~missing] = poses(name,x[~missing])
    delta,valid = target(p,R,ids,horizon)
    for t in np.flatnonzero(missing):
        valid[max(0,t-horizon):t+1] = False
    return (delta,valid),int(missing.sum())


def prepare(data,motion,stats):
    data = list(data)
    rgb = data[0].astype("f")
    train = rgb[data[6]==0]
    mean,std = train.mean(0),train.std(0).clip(12.)
    stats.update(rgb_mean=mean.tolist(),rgb_std=std.tolist())
    data[0] = (rgb-mean)/std
    if data[2].shape[1]==48:
        data[2] = np.pad(data[2],((0,0),(0,13)))
    if len(data[0])!=len(motion[0]):
        raise ValueError("motion alignment")
    return (*data,*motion)


def dataset(root):
    manifest = json.loads((root/"manifest.json").read_text())
    if [m["name"] for m in manifest]!=list(SOURCES):
        raise ValueError("invalid domains")
    sim,norm = simulation()
    sim = tensors(prepare(sim,sim_motion(),norm))
    stats = {"panda_sim":norm}
    blocks = []
    for i,m in enumerate(manifest):
        name = m["name"]
        data,norm = domain(root,m,i)
        with np.load(root/name/"signals.npz",allow_pickle=False) as f:
            x = f["state"]
            motion,bad = measured(name,x,f["episode"],m["fps"])
        norm.update(index=i,dim=x.shape[1],missing=bad)
        stats[name] = norm
        blocks.append(prepare(data,motion,norm))
    return tensors([np.concatenate(t) for t in zip(*blocks)]),sim,stats


def step(net,opt,b):
    cmd,delta = net(*b[:4])
    valid = b[9]
    loss = F.smooth_l1_loss(cmd,b[4])
    if valid.any():
        loss = loss+.35*F.smooth_l1_loss(delta[valid],b[8][valid])
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
    opt.step()


@torch.inference_mode()
def predict(net,data,ids,blank=False):
    out = []
    for ix in ids.split(1024):
        args = [x[ix] for x in data[:4]]
        if blank:
            args[0].zero_()
        a,b = net(*args)
        out.append(torch.cat([a.flatten(1),b],1))
    return torch.cat(out)


def score(data,ids,pred):
    if not len(ids):
        return None
    err = pred[:,:21].view(-1,3,7)-data[4][ids]
    valid = data[9][ids]
    motion = (pred[:,21:]-data[8][ids])[valid]*torch.tensor(SCALE)
    return dict(frames=len(ids),valid=int(valid.sum()),action=float(err[:,0].square().mean().sqrt()),
                chunk=float(err.square().mean().sqrt()),xyz_mm=float(motion[:,:3].norm(dim=1).mean()*1000),
                angle_deg=float(torch.rad2deg(motion[:,3:].norm(dim=1).mean())))


def fit(real,sim,seed,transfer,epochs):
    torch.manual_seed(seed)
    model = Aligned()
    train,val = [torch.where(real[6]==i)[0] for i in [0,1]]
    pool = torch.where(sim[6]==0)[0]
    if transfer:
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        for _ in range(4):
            for ix in pool[torch.randperm(len(pool))].split(768):
                step(model,opt,[x[ix] for x in sim])
    order = torch.Generator().manual_seed(seed+100)
    aug = torch.Generator().manual_seed(seed+200)
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    best = float("inf")
    history = []
    for epoch in range(epochs):
        for ix in train[torch.randperm(len(train),generator=order)].split(768):
            batch = [x[ix] for x in real]
            if transfer:
                sel = pool[torch.randint(len(pool),(64,),generator=aug)]
                batch = [torch.cat([a,b[sel]]) for a,b in zip(batch,sim)]
            step(model,opt,batch)
        metrics = score(real,val,predict(model,real,val))
        history.append(metrics)
        cost = metrics["chunk"]
        if cost<best:
            best,chosen,weights = cost,epoch+1,deepcopy(model.state_dict())
        print(seed,transfer,epoch+1,cost,flush=True)
    model.load_state_dict(weights)
    return model,dict(seed=seed,transfer=transfer,selected=chosen,validation=history)


def select(data,ids,control,transfer):
    base = score(data,ids,control)
    choices = []
    for w in (0.,.25,.5,.75,1.):
        r = score(data,ids,control*(1-w)+transfer*w)
        if all(r[k]<=base[k] for k in ("action","chunk","xyz_mm","angle_deg")):
            choices.append((r["chunk"],w))
    return min(choices)[1]


def train(root,out,seeds,epochs):
    torch.set_num_threads(2)
    real,sim,stats = dataset(root)
    out.mkdir(exist_ok=True,parents=True)
    report = dict(runs=[],source=digest(root/"manifest.json"),sim=digest(DATA/"corpus/manifest.json"))
    models,files = [],{}
    for seed in seeds:
        for transfer in (True,False):
            net,log = fit(real,sim,seed,transfer,epochs)
            name = f"{seed}-{'mixed' if transfer else 'real'}.npz"
            np.savez_compressed(out/name,**{k:v.numpy() for k,v in net.state_dict().items()})
            files[name] = digest(out/name)
            models.append(net)
            report["runs"].append(log)
    val = torch.where(real[6]==1)[0]
    paired = torch.stack([predict(net,real,val) for net in models])
    weights = {}
    for name,cfg in stats.items():
        if name=="panda_sim":
            w = 1.
        else:
            mask = real[3][val]==cfg["index"]
            w = select(real,val[mask],paired[1::2,mask].mean(0),paired[0::2,mask].mean(0))
        cfg["mix"] = [v/len(seeds) for v in (w,1-w)]*len(seeds)
        weights[name] = w
    report["transfer_weight"] = weights
    (out/"policy.json").write_text(json.dumps(dict(domains=stats,weights=files)))
    for split,code in [("validation",1),("test",2)]:
        ids = torch.where(real[6]==code)[0]
        pred = torch.stack([predict(net,real,ids) for net in models])
        blank = torch.stack([predict(net,real,ids,True) for net in models])
        mix = torch.tensor([stats[n]["mix"] for n in SOURCES])[real[3][ids]].T[:,:,None]
        result = {}
        masks = {"all":torch.ones(len(ids),dtype=torch.bool),"novel":real[7][ids]}
        masks.update({name:real[3][ids]==i for i,name in enumerate(SOURCES)})
        for group,mask in masks.items():
            result[group] = {k:score(real,ids[mask],p[mask]) for k,p in dict(
                control=pred[1::2].mean(0),mixed=pred[0::2].mean(0),
                routed=(pred*mix).sum(0),no_image=(blank*mix).sum(0)).items()}
        report[split] = result
        if code==2:
            for log,p in zip(report["runs"],pred):
                log["test"] = score(real,ids,p)
    ids = torch.where(sim[6]==2)[0]
    report["simulation"] = score(sim,ids,torch.stack([predict(n,sim,ids) for n in models[::2]]).mean(0))
    (out/"fit.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--seeds",type=int,nargs="+",default=[23,24])
    args = parser.parse_args()
    if args.epochs<1 or len(set(args.seeds))!=len(args.seeds):
        parser.error("positive epoch count and unique seeds required")
    train(args.root,args.out,args.seeds,args.epochs)
