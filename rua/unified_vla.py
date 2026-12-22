"""Shared three-step, seven-channel policy. Actions remain in dataset-native units."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from torch import nn
from .robot_imitation import instruction

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase22"


def geometry(points):
    """Calibrated XYZ moments. Zero availability explicitly represents absent depth."""
    if points is None:
        return np.zeros(13,dtype="f")
    p = np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<8 or not np.isfinite(p).all():
        raise ValueError("invalid point cloud")
    cov = np.cov(p.T)
    return np.r_[1.,p.mean(0)*3,np.ptp(p,axis=0)*10,cov[np.triu_indices(3)]*1000].astype("f")


def sim_image(rgb):
    # The simulation corpus records a single camera. Keep the second slot neutral.
    import cv2
    if rgb.ndim!=3 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
        raise ValueError("expected RGB camera input")
    front = cv2.resize(rgb,(8,8),interpolation=cv2.INTER_AREA)
    return np.stack([front,np.full_like(front,128)]).reshape(-1)


class SharedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(192,48),nn.SiLU())
        self.pose = nn.Sequential(nn.Linear(13,24,bias=False),nn.Tanh())
        self.text = nn.Sequential(nn.Linear(256,48),nn.SiLU())
        self.body = nn.Sequential(nn.Linear(48,64),nn.SiLU())
        self.identity = nn.Embedding(5,16)
        self.core = nn.Sequential(nn.Linear(248,160),nn.SiLU(),nn.Linear(160,96),nn.SiLU())
        self.action = nn.Linear(96,22)

    def forward(self,image,language,state,domain):
        rgb = self.view(image.reshape(-1,2,192).float()/127.5-1).flatten(1)
        x = torch.cat([rgb,self.pose(state[:,48:]),self.text(language),
                       self.body(state[:,:48]),self.identity(domain)],1)
        pred = self.action(self.core(x))
        return pred[:,:21].reshape(-1,3,7),pred[:,21]


class Inference:
    def __init__(self,root=DATA):
        self.model = SharedPolicy()
        self.checkpoint = hashlib.sha256((root/"shared.npz").read_bytes()).hexdigest()
        self.stats = json.loads((root/"stats.json").read_text())
        with np.load(root/"shared.npz",allow_pickle=False) as f:
            self.model.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
        self.model.eval()

    @torch.inference_mode()
    def predict(self,name,frames,language,state,previous=None,points=None):
        stats = self.stats[name]
        if name=="panda_sim":
            image = sim_image(frames)
        else:
            if frames.shape!=(2,24,24,3) or frames.dtype!=np.uint8 or points is not None:
                raise ValueError("expected paired robot RGB without uncalibrated depth")
            image = frames.reshape(2,8,3,8,3,3).mean((2,4)).astype("u1")
        x = np.asarray(state,dtype="f")
        prior = x if previous is None else np.asarray(previous,dtype="f")
        if x.shape!=(stats["dim"],) or x.shape!=prior.shape or not np.isfinite([x,prior]).all():
            raise ValueError("invalid feedback")
        v = np.pad(np.r_[x,x-prior],(0,48-2*len(x)))
        v = ((v-np.array(stats["state_mean"],"f"))/np.array(stats["state_std"],"f")).clip(-8,8)
        body = np.r_[v,geometry(points)]
        act,stop = self.model(torch.from_numpy(image[None]),torch.from_numpy(instruction(language)[None]),
                              torch.from_numpy(body[None]),torch.tensor([stats["index"]]))
        native = act[0].numpy()*stats["action_std"]+stats["action_mean"]
        if not np.isfinite(native).all():
            raise ValueError("nonfinite proposal")
        return dict(action=native,end_score=float(stop.sigmoid()[0]),motion_authorized=False)
