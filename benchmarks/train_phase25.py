"""Identical donor batches for motion-only and joint motion + RGB-D training."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_phase21 import digest
from rua.pyramid import Pyramid

PLAN = Path(__file__).with_name("plan25.json")
SPEC = json.loads(PLAN.read_text())


def read(path,expected,keys):
    if digest(path)!=expected:
        raise ValueError("cache mismatch")
    with np.load(path,allow_pickle=False) as data:
        return [torch.from_numpy(data[k]) for k in keys]


def donors(cache):
    sources = {}
    for row in json.loads((cache/"index.json").read_text()):
        name = row["name"]
        if name==SPEC["target"]:
            continue
        values = read(cache/(name+".npz"),row["sha256"],("rgb","words","prev","y","rank"))
        if len(values[0])!=SPEC["donor_frames"] or not torch.all(values[-1]>0):
            raise ValueError("donor split")
        sources[name] = values[:-1]
    if set(sources)!={"droid_100","taco_play","austin_buds_dataset"}:
        raise ValueError("donor identity")
    return [torch.cat(items) for items in zip(*sources.values())],list(sources)


def surface(xyz):
    z = xyz[...,2]
    dx,dy = xyz.roll(-1,2)-xyz.roll(1,2),xyz.roll(-1,1)-xyz.roll(1,1)
    normals = F.normalize(torch.cross(dx,dy,dim=-1),dim=-1)
    valid = z>0
    for d in (1,2):
        for sign in (-1,1):
            valid &= (z.roll(sign,d)-z).abs()<.12
    valid[:,[0,-1]] = False
    valid[:,:,[0,-1]] = False
    return normals,valid


def sparse(xyz,generator):
    valid = xyz[...,2]>0
    hidden = valid&(torch.rand(valid.shape,generator=generator)<.5)
    return xyz.masked_fill(hidden[...,None],0.),hidden


def fit(data,depth,seed):
    torch.manual_seed(seed)
    model = Pyramid()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    motion_rng = torch.Generator().manual_seed(seed+100)
    depth_rng = torch.Generator().manual_seed(seed+200)
    history = []
    for step in range(300):
        ix = torch.randint(len(data[0]),(32,),generator=motion_rng)
        rgb,words,prev,y = [v[ix] for v in data]
        pred,_ = model(rgb,words,prev)
        loss = F.smooth_l1_loss(pred,y)
        if depth is not None:
            j = torch.randint(len(depth[0]),(12,),generator=depth_rng)
            images,xyz = (v[j] for v in depth)
            partial,hidden = sparse(xyz,depth_rng)
            normal,valid = surface(xyz)
            z,n,_ = model.rgbd(images,partial)
            depth_err = F.smooth_l1_loss(z[...,0][hidden],xyz[...,2][hidden],beta=.05)
            direction = (1.-(normal*n).sum(-1))[valid&hidden].mean()
            loss = loss+.3*depth_err+.08*direction
        if not torch.isfinite(loss):
            raise ValueError("invalid loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
        opt.step()
        if (step+1)%100==0:
            history.append(loss.item())
            print(seed,step+1,history[-1],flush=True)
    return model,history


def train(cache,out,arm):
    torch.set_num_threads(2)
    data,names = donors(cache)
    report = dict(plan=digest(PLAN),donors=names,cache=digest(cache/"index.json"),runs=[])
    depth = None
    if arm=="joint":
        scene = SPEC["rgbd_train"]
        record = json.loads((cache/(scene+".json")).read_text())
        if record["scene"]!=scene or scene==SPEC["rgbd_test"]:
            raise ValueError("scene split")
        depth = read(cache/(scene+".npz"),record["sha256"],("rgb","xyz"))
        report["depth"] = record
    elif arm!="motion":
        raise ValueError("bad arm")
    out.mkdir(exist_ok=True,parents=True)
    for seed in SPEC["seeds"]:
        net,history = fit(data,depth,seed)
        path = out/f"{arm}-{seed}.npz"
        np.savez_compressed(path,**{k:v.numpy() for k,v in net.state_dict().items()})
        report["runs"].append(dict(file=path.name,digest=digest(path),history=history,seed=seed))
    (out/(arm+".json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    train(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
