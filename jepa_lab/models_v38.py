"""Action-conditioned local dynamics and independent stage recognition."""
import numpy as np
import torch
from torch import nn

PHASES = ("approach","descend","close","lift","carry","place","release","retract",
          "rotate","push","pull","insert","swing","retry")
FAILURES = ("progress","missed_grasp","lost_load","misplaced","mechanism","complete")


def phase_name(s):
    return {"transit":"carry","grasp":"close","pre_insert":"carry","release_lip":"release",
            "release_horiz":"release","push_in":"push","pitch_fwd":"insert","align":"descend",
            "engage":"descend"}.get(s,s)


def state(p,prev,src,dst,obj,phase,op):
    # Metric coordinates relative to estimated source and destination.
    return np.r_[p[:3]-src,p[:3]-dst,obj-src,obj-dst,
                 abs(p[7]-p[8]),abs(prev[7]-prev[8]),p[:3]-prev[:3],
                 [float(phase_name(phase)==q) for q in PHASES],
                 [float(op==q) for q in ("in","on","open","close","turnon","push")]]


class World(nn.Module):
    def __init__(self):
        super().__init__()
        n = 17+len(PHASES)+6
        self.register_buffer("mean",torch.zeros(n))
        self.register_buffer("scale",torch.ones(n))
        self.embed = nn.Sequential(nn.Linear(n,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
        self.classifier = nn.Linear(48,len(FAILURES))
        self.verify = nn.Linear(48,1)
        self.forward_model = nn.Sequential(nn.Linear(55,80),nn.SiLU(),nn.Linear(80,7))

    def encode(self,x):
        return self.embed(((x-self.mean)/self.scale).clamp(-5,5))

    def forward(self,x,a):
        z = self.encode(x)
        return self.forward_model(torch.cat([z,a],-1)),self.verify(z).squeeze(-1),self.classifier(z)

    def rollout(self,x,a):
        delta = self.forward_model(torch.cat([self.encode(x),a],-1)).clamp(-3,3)*.01
        result = x.clone()
        result[:,:6] += delta[:,:3].repeat(1,2)
        result[:,6:12] += delta[:,3:6].repeat(1,2)
        result[:,13] = x[:,12]
        result[:,12] = (x[:,12]+delta[:,6]).clamp(0,.085)
        result[:,14:17] = delta[:,:3]
        return result
