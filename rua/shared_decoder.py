"""Shared tool motion supervised in SE(3), with embodiment-specific command adapters."""
import torch
from torch import nn


class SharedDecoder(nn.Module):
    def __init__(self,robots=4):
        super().__init__()
        self.robot = nn.Embedding(robots,12)
        self.vision = nn.Sequential(nn.Linear(640,80),nn.LayerNorm(80),nn.SiLU())
        self.policy = nn.Sequential(nn.Linear(80+256+48+12,128),nn.SiLU(),nn.Linear(128,32),nn.SiLU())
        self.body = nn.Linear(32,6)
        self.commands = nn.Sequential(nn.Linear(6+12+32,64),nn.SiLU(),nn.Linear(64,robots*7))

    def forward(self,x,robot):
        identity = self.robot(robot)
        latent = self.policy(torch.cat([self.vision(x[:,:640]),x[:,640:],identity],1))
        motion = self.body(latent)
        native = self.commands(torch.cat([motion,identity,latent],1)).reshape(len(x),-1,7)
        return motion,native[torch.arange(len(x),device=x.device),robot]


@torch.inference_mode()
def infer(bundle,name,features):
    """Offline only. Same normalized input layout as train_phase26.dataset."""
    from .aligned_vla import SCALE
    names = bundle["names"]
    if name not in names or features.ndim!=2 or features.shape[1]!=944 or not torch.isfinite(features).all():
        raise ValueError("invalid observation")
    model = SharedDecoder(len(names))
    model.load_state_dict(bundle["model"])
    motion,command = model.eval()(features.float(),torch.full((len(features),),names.index(name)))
    stats = bundle["norm"][name]
    native = command*torch.tensor(stats["action_std"])+torch.tensor(stats["action_mean"])
    return motion*torch.from_numpy(SCALE),native
