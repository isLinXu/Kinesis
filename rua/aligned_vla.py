"""Shared body-frame motion, native command adapters and offline inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from .robot_imitation import instruction
from .unified_vla import geometry,sim_image

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase23"
SCALE = np.array([.04]*3+[.15]*3,dtype="f")


def poses(name,x):
    if name=="austin_buds_dataset":
        # The final 16 entries store a column-major homogeneous transform.
        matrix = x[:,8:].reshape(-1,4,4).transpose(0,2,1)
        if not np.allclose(matrix[:,3],[0,0,0,1],atol=1e-4):
            raise ValueError("invalid homogeneous state")
        p,R = matrix[:,:3,3],matrix[:,:3,:3]
    elif name in ("taco_play","droid_100","utokyo_xarm_pick_and_place"):
        p,R = x[:,:3],Rotation.from_euler("xyz",x[:,3:6]).as_matrix()
    else:
        raise ValueError("unknown state convention")
    if (not np.isfinite(p).all() or not np.allclose(np.linalg.det(R),1,atol=.001)
            or not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=.001)):
        raise ValueError("invalid rigid transform")
    return p,R


def relative(p,R,q,S):
    inv = R.transpose(0,2,1)
    return np.c_[np.einsum("nij,nj->ni",inv,q-p),Rotation.from_matrix(inv@S).as_rotvec()].astype("f")


def target(p,R,ids,horizon):
    """Discard truncated horizons. Never reach across an episode boundary."""
    if horizon<1 or len(ids)!=len(p) or len(R)!=len(p) or not len(p):
        raise ValueError("invalid horizon or sequence")
    segment = np.cumsum(np.r_[True,ids[1:]!=ids[:-1]])
    i = np.arange(len(p))
    j = np.minimum(i+horizon,len(p)-1)
    valid = (j-i==horizon)&(segment[i]==segment[j])
    delta = np.zeros((len(p),6),dtype="f")
    delta[valid] = relative(p[valid],R[valid],p[j[valid]],R[j[valid]])/SCALE
    return delta,valid


class Aligned(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(nn.Linear(192,48),nn.LayerNorm(48),nn.SiLU())
        self.proprio = nn.Sequential(nn.Linear(61,64),nn.SiLU())
        self.language = nn.Sequential(nn.Linear(256,48),nn.SiLU())
        self.embodiment = nn.Embedding(5,16)
        self.fusion = nn.Sequential(nn.Linear(224,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.motion = nn.Linear(96,6)
        self.command = nn.Linear(102,5*21)

    def forward(self,image,words,state,domain):
        v = self.camera(image.reshape(-1,2,192)).flatten(1)
        z = self.fusion(torch.cat([v,self.proprio(state),self.language(words),self.embodiment(domain)],1))
        delta = self.motion(z)
        actions = self.command(torch.cat([z,delta],1)).reshape(-1,5,3,7)
        return actions[torch.arange(len(z)),domain],delta


def restore(path):
    model = Aligned()
    with np.load(path,allow_pickle=False) as f:
        model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return model.eval()


class Predictor:
    def __init__(self,root=DATA):
        self.config = json.loads((root/"policy.json").read_text())
        self.checkpoint = hashlib.sha256((root/"policy.json").read_bytes()).hexdigest()
        self.models = []
        for file,expected in self.config["weights"].items():
            if hashlib.sha256((root/file).read_bytes()).hexdigest()!=expected:
                raise ValueError("checkpoint mismatch")
            self.models.append(restore(root/file))

    @torch.inference_mode()
    def predict(self,name,frames,text,state,previous=None,points=None):
        cfg = self.config["domains"][name]
        if name=="panda_sim":
            rgb = sim_image(frames)
        else:
            if frames.shape!=(2,24,24,3) or frames.dtype!=np.uint8 or points is not None:
                raise ValueError("expected paired native RGB")
            rgb = frames.reshape(2,8,3,8,3,3).mean((2,4)).astype("u1").reshape(-1)
        x = np.asarray(state,dtype="f")
        old = x if previous is None else np.asarray(previous,dtype="f")
        if x.shape!=(cfg["dim"],) or x.shape!=old.shape or not np.isfinite([x,old]).all():
            raise ValueError("invalid state")
        vec = np.pad(np.r_[x,x-old],(0,48-2*len(x)))
        norm = lambda v,k:(v-np.asarray(cfg[k+"_mean"],"f"))/np.asarray(cfg[k+"_std"],"f")
        body = np.r_[norm(vec,"state").clip(-8,8),geometry(points)]
        args = [torch.from_numpy(a[None]) for a in (norm(rgb,"rgb"),instruction(text),body)]
        actions = np.zeros((3,7))
        motion = np.zeros(6)
        for net,weight in zip(self.models,cfg["mix"]):
            if weight:
                a,m = net(*args,torch.tensor([cfg["index"]]))
                actions += a[0].numpy()*weight
                motion += m[0].numpy()*weight
        commands = actions*cfg["action_std"]+cfg["action_mean"]
        if not np.isfinite(commands).all() or not np.isfinite(motion).all():
            raise ValueError("invalid prediction")
        return dict(action=commands,body_delta=motion*SCALE,motion_authorized=False)


class CalibratedPredictor(Predictor):
    """Offline real observation forecasts with validation-fitted rotation gain."""
    def __init__(self,root=DATA):
        super().__init__(root)
        audit = json.loads((root/"audit.json").read_text())
        if audit["checkpoint"]!=self.checkpoint:
            raise ValueError("stale calibration")
        self.gains = {name:row["rotation_gain"] for name,row in audit["domains"].items()
                      if name!="panda_sim"}

    def predict(self,name,frames,text,state,previous=None):
        if name not in self.gains or self.gains[name] not in (0.,.25,.5,.75,1.):
            raise ValueError("uncalibrated source")
        result = super().predict(name,frames,text,state,previous)
        result["raw_delta"] = result["body_delta"].copy()
        result["body_delta"][3:] *= self.gains[name]
        return result
