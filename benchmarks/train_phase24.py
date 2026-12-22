"""Paired fixed-budget intervention. Test scores are computed in a separate process."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase23 import measured,domain,SOURCES,digest
from rua.detail_policy import DetailNet

PLAN = Path(__file__).with_name("design24.json")
SPEC = json.loads(PLAN.read_text())


def dataset(src,cache):
    index = json.loads((cache/"index.json").read_text())
    rows = json.loads((src/"manifest.json").read_text())
    if index["source"]!=digest(src/"manifest.json") or [m["name"] for m in rows]!=list(SOURCES):
        raise ValueError("changed manifest")
    domains,configs = [],{}
    for i,m in enumerate(rows):
        name = m["name"]
        raw,cfg = domain(src,m,i)
        with np.load(src/name/"signals.npz",allow_pickle=False) as f:
            x = f["state"]
            (delta,valid),_ = measured(name,x,f["episode"],m["fps"])
        cameras = []
        for j in range(2):
            row = index["views"][2*i+j]
            path = cache/(name+str(j)+".npy")
            if row["key"]!=path.stem or digest(path)!=row["features"]:
                raise ValueError("changed camera features")
            cameras.append(np.load(path,mmap_mode="r"))
        frames = np.stack(cameras,axis=2)
        train = np.flatnonzero((raw[6]==0)&valid)
        # The same target support and image statistics are used for every arm.
        pool = np.random.default_rng(240+i).permutation(train)[:SPEC["support_frames"]]
        sample = frames[pool].astype("f")
        mean = sample.mean((0,3,4),keepdims=True)[0]
        std = sample.std((0,3,4),keepdims=True)[0].clip(5.)
        cfg.update(dim=x.shape[1],mean=mean[0].tolist(),std=std[0].tolist(),support=len(pool))
        configs[name] = cfg
        tensors = [frames,raw[1],raw[2],np.c_[delta,raw[4][:,0]],valid,raw[6],raw[7],pool,mean,std]
        domains.append([torch.from_numpy(np.ascontiguousarray(v)) for v in tensors])
    return domains,configs


def inputs(data,ids,coarse=False):
    i = int(coarse)
    return ((data[0][ids,i].float()-data[8][i])/data[9][i],data[1][ids],data[2][ids])


@torch.inference_mode()
def predict(net,data,ids,coarse=False,ablate=None):
    out = []
    for ix in ids.split(512):
        rgb,lang,state = inputs(data,ix,coarse)
        if ablate=="vision":
            rgb.zero_()
        if ablate=="text":
            lang.zero_()
        out.append(net(rgb,lang,state))
    return torch.cat(out)


def fit(domains,target,seed,arm):
    torch.manual_seed(seed)
    model = DetailNet()
    data = domains[target]
    donors = [i for i in range(len(domains)) if i!=target]
    coarse = arm=="coarse"
    for pre,count in ((True,SPEC["pretrain"]),(False,SPEC["adapt"])):
        opt = torch.optim.AdamW(model.parameters(),lr=.002)
        generator = torch.Generator().manual_seed(seed+int(pre)*100)
        for step in range(count):
            source = donors[step%len(donors)] if pre and arm!="target" else target
            group = domains[source]
            pool = group[7]
            ids = pool[torch.randint(len(pool),(SPEC["batch"],),generator=generator)]
            y = group[3][ids]
            if pre and arm=="permuted":
                y = y.roll(len(ids)//2,0)
            p = model(*inputs(group,ids,coarse))
            loss = F.smooth_l1_loss(p[:,:6],y[:,:6])
            if not pre:
                loss = loss+F.smooth_l1_loss(p[:,6:],y[:,6:])
            opt.zero_grad()
            loss.backward()
            opt.step()
    ids = torch.where((data[5]==1)&data[4])[0]
    err = predict(model,data,ids,coarse)-data[3][ids]
    return model,float(err[:,:6].square().mean()+err[:,6:].square().mean())


def train(src,cache,out):
    torch.set_num_threads(2)
    domains,cfg = dataset(src,cache)
    out.mkdir(exist_ok=True,parents=True)
    report = dict(design=digest(PLAN),cache=digest(cache/"index.json"),domains=cfg,weights={},runs=[])
    for i,name in enumerate(SOURCES):
        for seed in SPEC["seeds"]:
            for arm in SPEC["arms"]:
                net,val = fit(domains,i,seed,arm)
                key = f"{i}-{seed}-{arm}.npz"
                np.savez_compressed(out/key,**{k:v.numpy() for k,v in net.state_dict().items()})
                report["weights"][key] = digest(out/key)
                report["runs"].append(dict(source=name,seed=seed,arm=arm,file=key,validation=val))
                print(key,val,flush=True)
        group = [r for r in report["runs"] if r["source"]==name]
        chosen = min(("target","donor"),key=lambda a:sum(r["validation"] for r in group if r["arm"]==a))
        cfg[name]["selected"] = [r["file"] for r in group if r["arm"]==chosen]
    (out/"models.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    train(*map(Path,sys.argv[1:]))
