"""Action-conditioned finger loads, tangential slip and support persistence."""
import torch
from torch import nn
from .contact_v40 import DIM
from .protocol_v42 import WEIGHTS


class Skill(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(DIM+4))
        self.register_buffer("scale",torch.ones(DIM+4))
        self.contact = nn.Sequential(nn.Linear(DIM+11,128),nn.SiLU(),nn.Linear(128,96),
                                     nn.SiLU(),nn.Linear(96,5))
        self.q = nn.Sequential(nn.Linear(DIM+4,96),nn.SiLU(),nn.Linear(96,3))

    def norm(self,x):
        return ((x-self.mean)/self.scale).clamp(-5,5)

    def forward(self,x,a):
        return self.contact(torch.cat((self.norm(x),a),-1))

    def values(self,x):
        return self.q(self.norm(x))


def predict(models,x,a):
    y = torch.stack([m(x,torch.as_tensor(a,dtype=x.dtype)) for m in models])
    return torch.cat([y[...,:2].clamp(0,6).expm1(),y[...,2:].sigmoid()],-1).mean(0)


def select(q,ungated=False):
    k = int(q.mean(0).argmax())
    delta = q[:,k]-q[:,0]
    allow = (ungated or (delta.min()>0 and delta.mean()-delta.std(unbiased=False)>.018))
    return k,k if allow else 0


def load42():
    saved = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    nets = []
    for weights in saved["models"]:
        m = Skill()
        m.load_state_dict(weights)
        nets.append(m.eval())
    return nets
