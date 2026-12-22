"""Synthetic surface supervision with missing points and depth noise."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.surface_policy import SurfaceNet


def sample(rng,n):
    angles = rng.uniform([-14,-14,-180],[14,14,180],(n,3))
    r = Rotation.from_euler("xyz",angles,degrees=True).as_matrix()
    xy = rng.uniform(-.5,.5,(n,192,2))*rng.uniform([.036,.085],[.05,.104],(n,1,2))
    xyz = xy@r[:,:,:2].transpose(0,2,1)+rng.normal(0,.00032,(n,192,3))
    yaw = np.arctan2(r[:,1,0],r[:,0,0])
    target = np.c_[np.cos(2*yaw),np.sin(2*yaw),r[:,:,2]]
    return torch.tensor(xyz,dtype=torch.float32),torch.tensor(target,dtype=torch.float32)


def train(out):
    torch.set_num_threads(2)
    torch.manual_seed(24)
    rng = np.random.default_rng(24)
    net = SurfaceNet()
    opt = torch.optim.AdamW(net.parameters(),lr=.004)
    losses = []
    for i in range(600):
        x,y = sample(rng,96)
        loss = (net(x)-y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (i+1)%100==0:
            losses.append(loss.item())
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/"surface.npz",**{k:v.numpy() for k,v in net.state_dict().items()})
    (out/"surface.json").write_text(json.dumps(dict(seed=24,samples=57600,mse=losses),indent=2))


if __name__=="__main__":
    train(Path(sys.argv[1]))
