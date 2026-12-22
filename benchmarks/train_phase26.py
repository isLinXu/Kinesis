"""Paired depth ablation. All targets computed before frame sampling."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.demo_cache26 import episode
from benchmarks.train_phase21 import domain,scale
from benchmarks.train_phase23 import measured
from rua.aligned_vla import SCALE
from rua.robot_imitation import instruction
from rua.shared_decoder import SharedDecoder


def pool(a):
    import cv2
    return np.stack([cv2.resize(frame,(8,8),interpolation=cv2.INTER_AREA) for frame in a]).reshape(len(a),-1)


def taco(cache,index):
    blocks = []
    for i,row in enumerate(index):
        if not row["keep"]:
            continue
        with episode(cache,row) as a:
            x = a["robot_obs"][:,:14]
            words = np.stack([instruction(s.decode()) for s in a["instruction"]])
            rgb,depth = [],[]
            for view in ("static","gripper"):
                rgb.append(pool(a["rgb_"+view]))
                z = a["depth_"+view]
                support = pool((z>0).astype("f"))
                depth.extend([pool(z.clip(0,4))/support.clip(.001),support])
            blocks.append((np.hstack(rgb),np.hstack(depth),words,x,a["rel_actions_world"],
                           np.full(len(x),i),np.full(len(x),["train","cal","test"].index(row["split"]))))
    rgb,z,words,x,y,ids,part = [np.concatenate(b) for b in zip(*blocks)]
    diff = np.diff(x,axis=0,prepend=x[:1])
    diff[np.r_[True,np.diff(ids)!=0]] = 0
    state = np.pad(np.c_[x,diff],((0,0),(0,20)))
    norm = {}
    for key,value in (("state",state),("action",y),("depth",z)):
        mean,std = scale(value,part==0)
        norm[key+"_mean"],norm[key+"_std"] = mean.tolist(),std.tolist()
        value[:] = ((value-mean)/std).clip(-8,8) if key!="action" else (value-mean)/std
    return (rgb,words,state,None,y[:,None],None,part),norm,x,ids,z


def dataset(root,cache,out,*,validation=False):
    norm,groups = {},[]
    rng = np.random.default_rng(26)
    for i,m in enumerate(json.loads((root/"manifest.json").read_text())):
        name = m["name"]
        if name=="taco_play":
            data,norm[name],x,ids,z = taco(cache,json.loads((out/"index.json").read_text())["episodes"])
        else:
            data,norm[name] = domain(root,m,i)
            with np.load(root/name/"signals.npz") as f:
                x,ids = f["state"],f["episode"]
            z = None
        (motion,valid),_ = measured(name,x,ids,m["fps"])
        blocks = []
        for split in ((0,1,2) if validation else (0,2)):
            j = np.flatnonzero(valid&(data[6]==split))
            if split==0 and len(j)>3072:
                j = rng.choice(j,3072,replace=False)
            depth = z[j] if z is not None else np.zeros((len(j),256),"f")
            a = np.c_[data[0][j]/127.5-1,depth,data[1][j],data[2][j],motion[j],data[4][j,0]]
            if not len(j) or not np.isfinite(a).all():
                raise ValueError("empty or invalid supervision")
            blocks.append(torch.tensor(a,dtype=torch.float32))
        groups.append(blocks)
        print(name,[len(a) for a in blocks],flush=True)
    return norm,groups


def predict(net,batch,i,depth):
    x = batch[:,:-13].clone()
    if not depth:
        x[:,384:640] = 0
    return net(x,torch.full((len(x),),i,dtype=torch.long))


def fit(seed,depth,groups):
    torch.manual_seed(seed)
    net = SharedDecoder(len(groups))
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    for step in range(600):
        loss = 0
        for i,(train,_) in enumerate(groups):
            a = train[torch.randint(len(train),(64,))]
            m,n = predict(net,a,i,depth)
            loss += F.smooth_l1_loss(m,a[:,-13:-7])+F.smooth_l1_loss(n,a[:,-7:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def evaluate(net,i,a,depth):
    m,n = predict(net,a,i,depth)
    pred,true = [b.numpy()*SCALE for b in (m,a[:,-13:-7])]
    angle = (Rotation.from_rotvec(pred[:,3:]).inv()*Rotation.from_rotvec(true[:,3:])).magnitude()
    return dict(test=len(a),mm=float(np.linalg.norm(pred[:,:3]-true[:,:3],axis=1).mean()*1000),
                stationary_mm=float(np.linalg.norm(true[:,:3],axis=1).mean()*1000),
                deg=float(np.rad2deg(angle).mean()),native_rmse=float((n-a[:,-7:]).square().mean().sqrt()),
                mean_rmse=float(a[:,-7:].square().mean().sqrt()))


def train(root,cache,out):
    torch.set_num_threads(1)
    norm,groups = dataset(root,cache,out)
    report = []
    for seed in (2601,2602,2603):
        for depth in (False,True):
            net = fit(seed,depth,groups)
            for i,name in enumerate(norm):
                tr,te = groups[i]
                report.append(dict(seed=seed,depth=depth,name=name,train=len(tr),**evaluate(net,i,te,depth)))
            if seed==2601 and depth:
                torch.save(dict(model=net.state_dict(),norm=norm,names=list(norm)),out/"decoder.pt")
            print(seed,depth,flush=True)
    (out/"actions.json").write_text(json.dumps(report,allow_nan=False,indent=2))


if __name__=="__main__":
    train(*map(Path,sys.argv[1:]))
