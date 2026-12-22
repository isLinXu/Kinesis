"""Paired simulation transfer experiment. Real-only and transfer see identical real batches."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase20 import records
from benchmarks.train_phase21 import domain,scale,evaluate,SOURCES,SPLITS,digest
from rua.direct_vla import DATA,pixels,tokens
from rua.robot_imitation import instruction
from rua.multitask import COLORS,prompt
from rua.vla_geometry import COLORS as RGB
from rua.unified_vla import geometry,sim_image,SharedPolicy


def simulation():
    blocks = []
    for split,a in records(DATA/"corpus"):
        if not a["success"]:
            continue
        starts = np.flatnonzero((a["stage"]==0)&(np.roll(a["stage"],1)!=0))
        for start,end in zip(starts,[*starts[1:],len(a["time"])]):
            sl = slice(start,end)
            if a["failed"][sl].any():
                continue
            c,t = tokens(str(a["language"][start]))
            fid = a["frame"][start]
            pts = pixels(a["rgb"][fid],a["depth"][fid])
            xyz = pts[np.linalg.norm(pts[:,:3]-np.array(RGB[COLORS[c]])/255,axis=1)<.15,3:].copy()
            xyz[:,2] = 1-xyz[:,2]
            g = geometry(xyz)
            n = end-start
            x = a["state"][sl,:11]
            body = np.pad(np.c_[x,np.diff(x,axis=0,prepend=x[:1])],((0,0),(0,26)))
            y = np.c_[a["action"][sl,:3],a["rotation"][sl,:,0],a["action"][sl,3]].astype("f")
            chunk = y[np.minimum(np.arange(n)[:,None]+np.arange(3),n-1)]
            blocks.append((np.tile(sim_image(a["rgb"][fid]),(n,1)),np.tile(instruction(prompt(c,t,True)),(n,1)),
                           np.c_[body,np.tile(g,(n,1))],np.full(n,4),chunk,
                           np.r_[np.zeros(n-1),1].astype("f"),np.full(n,SPLITS.index(split)),np.zeros(n,bool)))
    data = [np.concatenate(t) for t in zip(*blocks)]
    train = data[6]==0
    mu,sd = scale(data[2][:,:48],train)
    center,width = scale(data[4][:,0],train)
    data[2][:,:48] = ((data[2][:,:48]-mu)/sd).clip(-8,8)
    data[4] = (data[4]-center)/width
    stats = dict(state_mean=mu,state_std=sd,action_mean=center,action_std=width)
    return data,dict(index=4,dim=11,**{k:v.tolist() for k,v in stats.items()})


def tensors(rows):
    return [torch.from_numpy(np.ascontiguousarray(t)) for t in rows]


def step(net,opt,batch):
    rgb,lang,state,robot,y,end = batch
    pred,score = net(rgb,lang,state,robot)
    loss = F.smooth_l1_loss(pred,y)+.03*F.binary_cross_entropy_with_logits(score,end,pos_weight=torch.tensor(60.))
    opt.zero_grad()
    loss.backward()
    opt.step()


def run(real,sim,seed,transfer,epochs):
    torch.manual_seed(seed)
    net = SharedPolicy()
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    sim_ids = torch.where(sim[6]==0)[0]
    if transfer:
        for _ in range(6):
            for ix in sim_ids[torch.randperm(len(sim_ids))].split(512):
                step(net,opt,[x[ix] for x in sim[:6]])
    pre = evaluate(net,sim,torch.where(sim[6]==2)[0]) if transfer else None
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    order = torch.Generator().manual_seed(seed+1000)
    replay = torch.Generator().manual_seed(seed+2000)
    train,val,test = [torch.where(real[6]==i)[0] for i in range(3)]
    history = []
    best = float("inf")
    for epoch in range(1,epochs+1):
        for ix in train[torch.randperm(len(train),generator=order)].split(512):
            batch = [x[ix] for x in real[:6]]
            if transfer:
                sel = sim_ids[torch.randint(len(sim_ids),(96,),generator=replay)]
                batch = [torch.cat([x,y[sel]]) for x,y in zip(batch,sim)]
            step(net,opt,batch)
        cost = evaluate(net,real,val)["chunk"]
        history.append(cost)
        if cost<best:
            best,selected,weights = cost,epoch,deepcopy(net.state_dict())
        print(seed,transfer,epoch,cost,flush=True)
    net.load_state_dict(weights)
    report = dict(seed=seed,transfer=transfer,selected=selected,validation=history,
                  test=evaluate(net,real,test),novel=evaluate(net,real,test[real[7][test]]),
                  domains={n:evaluate(net,real,test[real[3][test]==i]) for i,n in enumerate(SOURCES)})
    if transfer:
        report["pretrain"] = pre
        ids = torch.where(sim[6]==2)[0]
        report["sim"] = evaluate(net,sim,ids)
        blind = list(sim)
        blind[2] = sim[2].clone()
        blind[2][:,48:] = 0
        report["without_cloud"] = evaluate(net,blind,ids)
    return report,weights


def train(root,out,epochs,seeds):
    torch.set_num_threads(2)
    out.mkdir(exist_ok=True,parents=True)
    meta = json.loads((root/"manifest.json").read_text())
    if [m["name"] for m in meta]!=list(SOURCES):
        raise ValueError("domain mismatch")
    parts = []
    sim,stats_sim = simulation()
    sim = tensors(sim)
    stats = {"panda_sim":stats_sim}
    for i,m in enumerate(meta):
        data,norm = domain(root,m,i)
        data = list(data)
        data[2] = np.pad(data[2],((0,0),(0,13)))
        parts.append(data)
        with np.load(root/m["name"]/"signals.npz",allow_pickle=False) as f:
            stats[m["name"]] = dict(index=i,dim=f["state"].shape[1],**norm)
    real = tensors([np.concatenate(t) for t in zip(*parts)])
    del parts,data
    (out/"stats.json").write_text(json.dumps(stats))
    result = dict(real=digest(root/"manifest.json"),sim=digest(DATA/"corpus/manifest.json"),runs=[])
    best = float("inf")
    for seed in seeds:
        for transfer in (True,False):
            report,weights = run(real,sim,seed,transfer,epochs)
            if transfer and min(report["validation"])<best:
                best = min(report["validation"])
                result["deployment_seed"] = seed
                np.savez_compressed(out/"shared.npz",**{k:v.numpy() for k,v in weights.items()})
            result["runs"].append(report)
            (out/"fit.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--seeds",type=int,nargs="+",default=[22,23])
    args = p.parse_args()
    train(args.root,args.output,args.epochs,args.seeds)
