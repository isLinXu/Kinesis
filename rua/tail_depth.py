"""Estimate large-error risk from observable patch statistics only."""
import numpy as np
import torch
from torch import nn
from .sensor_adapter import candidates,route
from .ray_depth import patches


def classifier():
    return nn.Sequential(nn.Linear(15,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))


@torch.inference_mode()
def features(net,spec,rgb,z,v,u,view):
    x,base,ok = patches(rgb,z,v,u,view=="gripper")
    x = x[ok]
    mu,b = net(torch.from_numpy(x))
    values,s = candidates(x,mu.numpy(),b.numpy())
    delta,width = route(spec,values,s)
    d = 10*np.sinh(x[:,:24])
    valid = x[:,24:48]>0
    rgbdiff = np.linalg.norm(x[:,48:120].reshape(-1,24,3),axis=-1)
    # Use near-neighbour disagreement and opposite-edge consistency.
    a = np.abs(d)
    pairs = valid & valid[:,::-1]
    spread = np.where(pairs,np.abs(d+d[:,::-1]),0)
    f = np.c_[width,s,b.numpy(),abs(delta),abs(values[:,1]-values[:,2]),
              a.mean(1),a.max(1),spread.mean(1),spread.max(1),rgbdiff.mean(1)*100,
              rgbdiff.max(1)*100,valid.sum(1),base[ok]*10,
              np.full(len(x),view=="gripper"),np.full(len(x),view=="tum")]
    return ok,base[ok]+delta/1000,width,np.log1p(f).astype("f")


class Guard:
    def __init__(self,path):
        model = torch.load(path,weights_only=True,map_location="cpu")
        self.net = classifier()
        self.net.load_state_dict(model["state"])
        self.net.eval()
        self.threshold = model["threshold"]

    @torch.inference_mode()
    def estimate(self,backbone,spec,rgb,z,uv,view):
        uv = np.asarray(uv)
        if uv.ndim!=2 or uv.shape[1]!=2 or uv.dtype.kind not in "iu" or not len(uv):
            raise ValueError("invalid pixels")
        ok,p,w,x = features(backbone,spec,rgb,z,*uv.astype(np.int64).T[::-1],view)
        score = self.net(torch.from_numpy(x)).flatten().sigmoid().numpy()
        use = np.isfinite(p)&(p>0)&(score<=self.threshold[view])
        result = np.full(len(ok),np.nan)
        risk = np.ones(len(ok))
        risk[ok] = score
        ok[ok] = use
        result[ok] = p[use]
        return result,risk,ok
