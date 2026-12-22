"""Independent geometric consistency check on observed 3-D grasp surfaces."""
import hashlib
import numpy as np
import torch
from torch import nn
from .detail_policy import DATA
from .visual_pick import Blocked


class SurfaceNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.point = nn.Sequential(nn.Linear(3,32),nn.SiLU(),nn.Linear(32,48),nn.SiLU())
        self.direction = nn.Sequential(nn.Linear(96,64),nn.SiLU(),nn.Linear(64,5))

    def forward(self,x):
        features = self.point((x-x.mean(1,keepdim=True))*40.)
        return self.direction(torch.cat((features.mean(1),features.amax(1)),dim=1))


def check_angles(raw,rotation):
    axis = np.asarray(rotation)
    if not np.isfinite(raw).all() or np.linalg.norm(raw[:2])<.35 or np.linalg.norm(raw[2:])<.35:
        raise Blocked("weak_surface")
    theta = .5*np.arctan2(raw[1],raw[0])
    delta = theta-np.arctan2(axis[1,1],axis[0,1])
    normal = raw[2:]/np.linalg.norm(raw[2:])
    return dict(jaw_deg=float(np.degrees(np.arccos(np.clip(abs(np.cos(delta)),0,1)))),
                normal_deg=float(np.degrees(np.arccos(np.clip(-normal@axis[:,2],-1,1)))))


class SurfaceCheck:
    def __init__(self,path=DATA/"surface.npz"):
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.model = SurfaceNet()
        with np.load(path,allow_pickle=False) as data:
            self.model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
        self.model.eval()

    @torch.inference_mode()
    def predict(self,xyz):
        p = np.asarray(xyz,dtype="f")
        if p.ndim!=2 or p.shape[1]!=3 or len(p)<80 or not np.isfinite(p).all():
            raise Blocked("invalid_surface")
        return self.model(torch.from_numpy(p[None]))[0].numpy()
