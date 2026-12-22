"""Masked depth regression on native image rays with a learned aleatoric scale."""
import numpy as np
import torch
from torch import nn


def patches(rgb,z,v,u,wrist):
    """No centre depth enters the features, even during training."""
    h,w = z.shape
    if rgb.shape!=(h,w,3) or np.any((v<2)|(u<2)|(u>=w-2)|(v>=h-2)):
        raise ValueError("invalid patch")
    y,x = np.nonzero(np.arange(25).reshape(5,5)!=12)
    ids = v[:,None]+y-2,u[:,None]+x-2
    d = z[ids]
    valid = np.isfinite(d)&(d>0)
    count = valid.sum(1)
    # Lower median over available neighbours.
    center = np.sort(np.where(valid,d,np.inf),1)[np.arange(len(v)),(count-1)//2]
    center[count==0] = 0
    offsets = np.where(valid,d-center[:,None],0)
    color = (rgb[ids].astype("f")-rgb[v,u][:,None])/255
    feats = np.c_[np.arcsinh(offsets*100),valid,color.reshape(len(v),72),
                  center,u/w,v/h,np.full(len(v),wrist)].astype("f")
    return feats,center,count>=8


class RayDepth(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(124,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x):
        mu,log = super().forward(x).unbind(-1)
        return mu,log.clamp(-2,7).exp()


def project(uv,z,radius,K):
    """Camera-space XYZ and rank-one covariance proxy along each calibrated ray."""
    K = np.asarray(K,float)
    if (K.shape!=(3,3) or not np.isfinite(K).all() or not np.allclose(K[2],[0,0,1])
            or K[0,0]<=0 or K[1,1]<=0 or not np.isfinite(np.c_[uv,z,radius]).all()
            or np.any(z<=0) or np.any(radius<0)):
        raise ValueError("invalid calibration or range")
    rays = np.c_[uv,np.ones(len(z))]@np.linalg.inv(K).T
    band = rays*radius[:,None]
    return rays*z[:,None],band[:,:,None]*band[:,None,:]


@torch.inference_mode()
def estimate(net,rgb,z,uv,wrist,q):
    """Return metric predictions, calibrated radii and a support mask at integer pixels."""
    uv = np.asarray(uv)
    if (uv.ndim!=2 or uv.shape[1]!=2 or uv.dtype.kind not in "iu" or not len(uv)
            or not np.isfinite(q) or q<=0):
        raise ValueError("invalid query")
    x,center,ok = patches(rgb,z,*uv.astype(np.int64).T[::-1],wrist)
    delta,scale = net(torch.from_numpy(x))
    pred = center+delta.numpy()/1000
    radius = scale.numpy()*q/1000
    ok &= np.isfinite(pred)&(pred>0)&np.isfinite(radius)&(radius>0)
    return np.where(ok,pred,np.nan),np.where(ok,radius,np.inf),ok
