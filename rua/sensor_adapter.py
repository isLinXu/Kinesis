"""Calibrate a frozen depth model using local support and held-out frames."""
import numpy as np


def candidates(x,mu,scale):
    # All offsets relative to the observed lower median, in millimetres.
    valid = x[:,24:48]>0
    d = 10*np.sinh(x[:,:24])
    y,u = np.nonzero(np.arange(25).reshape(5,5)!=12)
    dist = (y-2)**2+(u-2)**2
    rgb = np.linalg.norm(x[:,48:120].reshape(-1,24,3),axis=-1)
    w = valid*np.exp(-dist/2-4*rgb)
    local = (w*d.clip(-20,20)).sum(1)/w.sum(1).clip(1e-8)
    spread = (w*abs(d).clip(0,200)).sum(1)/w.sum(1).clip(1e-8)
    if not np.isfinite(np.c_[mu,scale,local,spread]).all() or np.any(scale<=0):
        raise ValueError("bad prediction")
    return np.c_[np.zeros(len(mu)),mu,local,(local+mu)/2],np.sqrt(scale*(1+spread))


def fit(selection,calibration):
    # Each row contains signed residuals from the baseline, neural, spatial
    # and blended predictors, followed by a positive local scale.
    if min(len(selection),len(calibration))<100:
        raise ValueError("insufficient calibration")
    if any(a.shape[1]!=5 or not np.isfinite(a).all() or (a[:,-1]<=0).any()
           for a in (selection,calibration)):
        raise ValueError("invalid calibration")
    edges = np.unique(np.quantile(selection[:,-1],[.25,.5,.75]))
    spec = dict(edges=edges.tolist(),groups=[])
    for i in range(len(edges)+1):
        a,b = [r[np.searchsorted(edges,r[:,-1])==i] for r in (selection,calibration)]
        if min(len(a),len(b))<20:
            raise ValueError("sparse calibration stratum")
        j = int(np.argmin(np.abs(a[:,:4]).mean(0)))
        score = abs(b[:,j])/b[:,-1]
        k = int(np.ceil(.9*(len(b)+1)))-1
        spec["groups"].append(dict(choice=j,q=float(np.sort(score)[k]),count=len(b)))
    return spec


def route(spec,values,scale):
    if values.shape!=(len(scale),4) or not np.isfinite(np.c_[values,scale]).all() or np.any(scale<=0):
        raise ValueError("invalid inference")
    idx = np.searchsorted(spec["edges"],scale)
    col = np.array([g["choice"] for g in spec["groups"]])[idx]
    radius = np.array([g["q"] for g in spec["groups"]])[idx]*scale
    return values[np.arange(len(col)),col],radius


def estimate(net,spec,rgb,z,uv,wrist=False):
    """Masked depth and radius in metres. Supply the matching camera adapter."""
    import torch
    from .ray_depth import patches
    uv = np.asarray(uv)
    if uv.ndim!=2 or uv.shape[1]!=2 or uv.dtype.kind not in "iu" or not len(uv):
        raise ValueError("invalid pixel query")
    x,base,ok = patches(rgb,z,*uv.astype(np.int64).T[::-1],wrist)
    pred = np.full(len(base),np.nan)
    radius = np.full(len(base),np.inf)
    if ok.any():
        with torch.inference_mode():
            mu,b = net(torch.from_numpy(x[ok]))
        values,scale = candidates(x[ok],mu.numpy(),b.numpy())
        residual,width = route(spec,values,scale)
        pred[ok] = base[ok]+residual/1000
        radius[ok] = width/1000
    valid = ok & np.isfinite(pred) & (pred>0) & np.isfinite(radius)
    return np.where(valid,pred,np.nan),np.where(valid,radius,np.inf),valid
