"""Multi-head residual state estimator and corrective policy."""
import torch
from torch import nn


class Dynamics(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.register_buffer("mu",torch.zeros(dim))
        self.register_buffer("sigma",torch.ones(dim))
        self.encoder = nn.Sequential(nn.Linear(dim,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.pose = nn.Linear(64,6)
        self.physical = nn.Linear(64,4)  # finger, support, subgoal, support-plane clearance
        self.release = nn.Sequential(nn.Linear(67,32),nn.SiLU(),nn.Linear(32,1))
        self.correction = nn.Linear(64,3)

    def forward(self,x):
        h = self.encoder(((x-self.mu)/self.sigma).clamp(-5,5))
        physics = self.physical(h)
        release = self.release(torch.cat([h,physics[...,[0,1,3]]],-1))
        return self.pose(h),physics,release,self.correction(h).tanh()
