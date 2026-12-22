"""Local contact model and conservative discrete residual policy."""
from collections import deque
import numpy as np
import torch
from torch import nn
from .models_v38 import PHASES
from .protocol_v40 import WEIGHTS

DIM = 17+len(PHASES)+6
GAINS = (1.,.78,1.14)


class Contact(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(DIM))
        self.register_buffer("scale",torch.ones(DIM))
        self.dynamics = nn.Sequential(nn.Linear(DIM+7,96),nn.SiLU(),nn.Linear(96,64),
                                      nn.SiLU(),nn.Linear(64,4))
        self.q = nn.Sequential(nn.Linear(DIM,64),nn.SiLU(),nn.Linear(64,3))

    def encode(self,x):
        return ((x-self.mean)/self.scale).clamp(-5,5)

    def forward(self,x,a):
        return self.dynamics(torch.cat([self.encode(x),a],-1))

    def values(self,x):
        return self.q(self.encode(x))

    def predict(self,x,a):
        y = self(x,torch.as_tensor(a,dtype=x.dtype))
        return (float(y[0].clamp(0,7).expm1()),*y[1:].sigmoid().tolist())


def load40():
    model = Contact()
    model.load_state_dict(torch.load(WEIGHTS,map_location="cpu",weights_only=True)["state"])
    return model.eval()


class Axis:
    """Fit a line or arc plane to recent loaded end-effector displacements."""
    def __init__(self):
        self.points = deque(maxlen=24)

    def update(self,p,prior,rotary):
        self.points.append(p.copy())
        if len(self.points)<6:
            return None
        pts = np.asarray(self.points)
        _,s,vt = np.linalg.svd(pts-pts.mean(0),full_matrices=False)
        if s[0]<.018 or (rotary and (s[1]<.003 or s[2]>.45*s[1])) or (not rotary and s[1]>.4*s[0]):
            return None
        direction = vt[-1 if rotary else 0]
        dot = direction@prior
        if abs(dot)<.85:
            return None
        v = .6*prior+.4*np.sign(dot)*direction
        return v/np.linalg.norm(v)
