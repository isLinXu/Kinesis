"""Bounded, simulation-only planar contact policy."""
import numpy as np
import torch
from torch import nn


def policy():
    return nn.Sequential(nn.Linear(3,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,4))


def imitate():
    torch.manual_seed(2701)
    net = policy()
    opt = torch.optim.Adam(net.parameters(),lr=.004)
    for _ in range(1800):
        theta = torch.rand(256,1)*2*torch.pi
        direction = torch.cat((theta.cos(),theta.sin()),1)
        distance = .023+torch.rand(256,1)*.30
        half = .018+torch.rand(256,1)*.014
        x = torch.cat((direction*distance,half),1)
        target = torch.cat((-.082*direction,(distance.clamp(max=.065)-half-.016)*direction),1)
        loss = (net(x*10)-target*10).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.inference_mode()
def waypoints(net,box,goal,half):
    x = np.c_[goal-box,half]
    if (not np.isfinite(x).all() or np.any(np.linalg.norm(x[:,:2],axis=1)>.35)
            or np.any((half<.018)|(half>.032))):
        raise ValueError("unreachable")
    result = net(torch.tensor(x*10,dtype=torch.float32)).numpy().reshape(-1,2,2)/10
    if not np.isfinite(result).all() or (np.linalg.norm(result,axis=2)>.11).any():
        raise ValueError("unsafe waypoint")
    return box[:,None,:]+result
