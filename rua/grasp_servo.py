"""Sparse RGB-D marker servo. All lengths in metres. Simulation only."""
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation

MARKS = np.array([[-.024,-.014,.028],[.024,-.014,.028],[.024,.014,.028],[-.024,.014,.028]])
HOME = np.array([0.,0.,.16,0.,0.,0.,.051])


def camera(position,rotation,noise):
    points = position[:,None,:]+MARKS@rotation.transpose(0,2,1)
    depth = .60-points[:,:,2]
    if np.any(depth<=.1):
        raise ValueError("out of camera range")
    uv = 420*points[:,:,:2]/depth[:,:,None]+[320.,240.]
    return np.concatenate((uv,depth[:,:,None]),2)+noise


def policy():
    return nn.Sequential(nn.Linear(16,96),nn.SiLU(),nn.Linear(96,96),nn.SiLU(),nn.Linear(96,7))


def inputs(pixels,phase):
    x = (pixels-[320.,240.,.53])/[75.,75.,.10]
    return torch.tensor(np.c_[x.reshape(len(x),12),np.eye(4)[phase]],dtype=torch.float32)


def train():
    torch.manual_seed(2804)
    rng = np.random.default_rng(2804)
    model = policy()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    n = 40000
    p = rng.uniform([-.09,-.09,.028],[.09,.09,.15],(n,3))
    r = Rotation.from_euler("xyz",rng.uniform([-.25,-.25,-1.25],[.25,.25,1.25],(n,3)))
    phase = rng.integers(0,4,n)
    x = inputs(camera(p,r.as_matrix(),rng.normal(size=(n,4,3))*[.10,.10,.00018]),phase)
    p[:,2] = np.choose(phase,[.15,p[:,2],p[:,2],.15])
    y = torch.tensor(np.c_[p*10,r.as_rotvec(),np.where(phase<2,1.02,.42)],dtype=torch.float32)
    for i in range(3500):
        if i in (2400,3200):
            opt.param_groups[0]["lr"] *= .25
        j = torch.randint(n,(256,))
        diff = (model(x[j])-y[j])*torch.tensor([1.,1.,1.,1.,1.,1.,2.])
        opt.zero_grad()
        diff.square().mean().backward()
        opt.step()
    return model.eval()


@torch.inference_mode()
def decode(model,pixels,phase):
    if (pixels.shape!=(len(phase),4,3) or not np.isfinite(pixels).all()
            or np.any(pixels[:,:,:2]<0) or np.any(pixels[:,:,:2]>=[640,480])
            or np.any((pixels[:,:,2]<.3)|(pixels[:,:,2]>.65)) or not np.isin(phase,[0,1,2,3]).all()):
        raise ValueError("invalid marker packet")
    action = model(inputs(pixels,phase)).numpy()*[.1,.1,.1,1.,1.,1.,.05]
    if (not np.isfinite(action).all() or (abs(action[:,:2])>.13).any()
            or (action[:,2]<.018).any() or (action[:,2]>.185).any()
            or (np.linalg.norm(action[:,3:6],axis=1)>1.65).any()
            or ((action[:,6]<.015)|(action[:,6]>.06)).any()):
        raise ValueError("out of bounds")
    return action


def fingers(cmd):
    r = Rotation.from_rotvec(cmd[:,3:6])
    axis = r.as_matrix()[:,:,0]*cmd[:,6,None]
    return np.c_[cmd[:,:3]-axis,cmd[:,:3]+axis,r.as_quat()]


PALETTE = np.array([[230,35,35],[30,220,30],[30,35,230],[235,220,25]],dtype="u1")


def landmarks(rgb,z):
    """Four distinct top markers in registered RGB and metric camera depth."""
    import cv2
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8 or z.shape!=(480,640):
        raise ValueError("camera format")
    points = []
    for color in PALETTE:
        mask = cv2.inRange(rgb,color-20,color+20)
        v,u = np.nonzero(mask)
        if not 5<=len(v)<=81 or np.ptp(u)>10 or np.ptp(v)>10:
            raise ValueError("missing or ambiguous marker")
        d = z[v,u]
        good = np.isfinite(d)&(d>.30)&(d<.65)
        if good.mean()<.8 or np.ptp(d[good])>.004:
            raise ValueError("inconsistent marker depth")
        points.append([u.mean(),v.mean(),np.median(d[good])])
    p = np.array(points)
    xyz = np.c_[(p[:,:2]-[320,240])/420,np.ones(4)]*p[:,2,None]
    lengths = np.linalg.norm(xyz-np.roll(xyz,1,axis=0),axis=1)
    if np.max(abs(lengths-[.028,.048,.028,.048]))>.004:
        raise ValueError("marker geometry")
    return p
