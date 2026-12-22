"""Shared image pyramid, sparse XYZ fusion and an offline body-motion adapter."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from .aligned_vla import SCALE,poses,relative
from .robot_imitation import instruction

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase25"


def block(a,b,k,stride):
    return nn.Sequential(nn.Conv2d(a,b,k,stride,k//2),nn.GroupNorm(4,b),nn.SiLU())


class Pyramid(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = block(3,8,5,4)
        self.middle = block(8,12,3,2)
        self.context = block(12,16,3,2)
        self.point = block(4,12,1,1)
        self.decoder = nn.Sequential(block(48,24,3,1),block(24,16,3,1),nn.Conv2d(16,4,1))
        self.view = nn.Sequential(nn.Linear(36*9,40),nn.LayerNorm(40),nn.SiLU())
        self.text = nn.Linear(256,24)
        self.fuse = nn.Sequential(nn.Linear(110,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.motion = nn.Linear(32,6)

    def encode(self,rgb):
        first = self.local(rgb.permute(0,3,1,2).float()/127.5-1.)
        mid = self.middle(first)
        return first,mid,self.context(mid)

    def rgbd(self,rgb,xyz):
        # Only observed points are provided. Holes are encoded as zero vectors.
        mask = (xyz[...,2:]>0).float()
        point = self.point(torch.cat((xyz,mask),-1).permute(0,3,1,2))
        maps = [F.interpolate(v,size=(24,24),mode="bilinear",align_corners=False)
                for v in self.encode(rgb)]
        raw = self.decoder(torch.cat([point,*maps],1)).permute(0,2,3,1)
        z = xyz[...,2:3].permute(0,3,1,2)
        pool = lambda t:F.avg_pool2d(t,5,1,2)
        weight = pool(mask.permute(0,3,1,2))
        base = torch.where(weight>0,pool(z)/weight.clamp_min(.001),torch.ones_like(z))
        base = base.permute(0,2,3,1)
        return base+.3*raw[:,:,:,:1].tanh(),F.normalize(raw[...,1:],dim=-1),base

    def forward(self,rgb,words,prev,scale=None):
        maps = self.encode(rgb.flatten(0,1))
        parts = [F.adaptive_avg_pool2d(x,3).flatten(1) for x in maps]
        if scale is not None:
            parts[scale] = torch.zeros_like(parts[scale])
        vision = self.view(torch.cat(parts,1)).reshape(len(words),80)
        state = prev.clamp(-4.,4.)
        z = self.fuse(torch.cat((vision,self.text(words),state),1))
        features = torch.cat((vision*.2,z,state,torch.ones_like(state[:,:1])),1)
        return self.motion(z),features


def adapt(features,residual):
    """Regularized residual regression. Each demonstration set is fit independently."""
    x,y = features.double(),residual.double()
    if len(x)==0:
        return torch.zeros(x.shape[1],y.shape[1])
    gram = x.T@x+torch.eye(x.shape[1],dtype=x.dtype)*(1.+.025*len(x))
    return torch.linalg.solve(gram,x.T@y).float()


def load(root,file,expected):
    path = root/file
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError("weight mismatch")
    model = Pyramid()
    with np.load(path,allow_pickle=False) as data:
        model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
    return model.eval()


class FewShot:
    def __init__(self,shots,root=DATA):
        meta = json.loads((root/"adaptation.json").read_text())
        if type(shots) is not int or shots not in meta["shots"]:
            raise ValueError("unsupported support count")
        self.models = []
        self.fps = meta["fps"]
        self.target = meta["target"]
        for row in meta["models"]:
            model = load(root,row["file"],row["digest"])
            path = root/row["adapter"]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row["adapter_digest"]:
                raise ValueError("adapter mismatch")
            with np.load(path,allow_pickle=False) as data:
                self.models.append((model,torch.from_numpy(data[str(shots)])))

    @torch.inference_mode()
    def predict(self,frames,text,state,previous=None):
        if frames.shape!=(2,96,96,3) or frames.dtype!=np.uint8:
            raise ValueError("expected paired RGB")
        x = np.asarray([state,state if previous is None else previous],dtype="f")
        if x.shape!=(2,8) or not np.isfinite(x).all() or not np.any(x,axis=1).all():
            raise ValueError("invalid xArm state")
        p,R = poses(self.target,x)
        velocity = -relative(p[:1],R[:1],p[1:],R[1:])*(.2*self.fps)/SCALE
        args = [torch.from_numpy(v) for v in (frames[None],instruction(text)[None],velocity)]
        out = []
        for model,w in self.models:
            delta,z = model(*args)
            out.append(delta+z@w)
        value = torch.stack(out).mean(0)[0].numpy()*SCALE
        if not np.isfinite(value).all():
            raise ValueError("bad prediction")
        return dict(body_delta=value,motion_authorized=False)


def supported_depth(observed,estimate):
    """Reject discontinuities and sparse neighborhoods; units are metres."""
    z = observed[:,None]
    def pool(x):
        return F.max_pool2d(x,5,1,2)
    valid = z>0
    high = pool(z)
    low = -pool(torch.where(valid,-z,-torch.inf))
    count = F.avg_pool2d(valid.float(),5,1,2)*25
    mean = F.avg_pool2d(z,5,1,2)*25/count.clamp_min(1.)
    return ((count>=6)&(high-low<=.08)&((estimate[:,None]-mean).abs()<=.04)
            &(estimate[:,None]>=.25)&(estimate[:,None]<=5.)&~valid)[:,0]


class RegisteredSurface:
    """One registered RGB-D view. Intrinsics refer to the supplied 24x24 ray grid."""
    def __init__(self,root=DATA):
        meta = json.loads((root/"joint.json").read_text())
        self.models = [load(root,r["file"],r["digest"]) for r in meta["runs"]]

    @torch.inference_mode()
    def reconstruct(self,rgb,depth_m,rays):
        z = np.asarray(depth_m,dtype="f")
        grid = np.asarray(rays,dtype="f")
        if (rgb.shape!=(96,96,3) or rgb.dtype!=np.uint8 or z.shape!=(24,24)
                or grid.shape!=(24,24,3) or not np.isfinite(grid).all()
                or not np.allclose(grid[...,2],1.) or not np.isfinite(z).all()
                or np.any(z<0) or np.any(z>5.) or np.any((z>0)&(z<.25))):
            raise ValueError("invalid registered observation")
        observed = z>0
        if not observed.any():
            raise ValueError("no depth evidence")
        args = torch.tensor(rgb[None]),torch.tensor((grid*z[...,None])[None])
        values = [net.rgbd(*args) for net in self.models]
        estimate = torch.stack([v[0] for v in values]).mean(0)[0,:,:,0].numpy()
        normal = F.normalize(torch.stack([v[1] for v in values]).mean(0),dim=-1)[0].numpy()
        filled = supported_depth(torch.tensor(z[None]),torch.tensor(estimate[None]))[0].numpy()
        # Local interpolation is more accurate in the retained smooth regions.
        local = values[0][2][0,:,:,0].numpy()
        completed = np.where(filled,local,z)
        normal[~(filled|observed)] = 0.
        return dict(xyz=grid*completed[...,None],normal=normal,observed=observed,filled=filled,
                    candidate_depth_m=estimate,
                    motion_authorized=False)
