"""Tool-frame contact, completion, and five-step persistence predictions."""
import torch
from torch import nn
from .contact_v40 import DIM
from .protocol_v41 import WEIGHTS

SCALE = [20.]*3+[.6]*3


def family(language,op):
    if "microwave" in language:
        return "door" if op=="close" else "cavity"
    if op=="turnon":
        return "knob"
    if op in ("open","close") or "drawer" in language:
        return "drawer_"+op
    return "placement"


class Physics(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(DIM+4))
        self.register_buffer("scale",torch.ones(DIM+4))
        self.features = nn.Sequential(nn.Linear(DIM+4,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU())
        self.contact = nn.Sequential(nn.Linear(71,96),nn.SiLU(),nn.Linear(96,7))
        self.done = nn.Linear(64,1)
        self.q = nn.Sequential(nn.Linear(DIM+4,96),nn.SiLU(),nn.Linear(96,3))

    def norm(self,x):
        return ((x-self.mean)/self.scale).clamp(-5,5)

    def values(self,x):
        return self.q(self.norm(x))

    def forward(self,x,a):
        z = self.features(self.norm(x))
        return torch.cat((self.contact(torch.cat((z,a),-1)),self.done(z)),-1)

    def predict(self,x,a):
        pred = self(x,torch.as_tensor(a,dtype=x.dtype))
        return (pred[:6]*x.new_tensor(SCALE)).numpy(),*pred[6:].sigmoid().tolist()


def load41():
    blob = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    net = Physics()
    net.load_state_dict(blob["state"])
    return net.eval(),blob["thresholds"]
