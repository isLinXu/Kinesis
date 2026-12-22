"""Instruction-conditioned RGB-D attention trained directly on approach actions."""
import numpy as np
from .vla_policy import tokens, ALIASES


def token_id(prompt):
    words = set(tokens(prompt))
    matches = [i for i,aliases in enumerate(ALIASES) if words.intersection(aliases)]
    if len(matches)!=1:
        raise ValueError("ambiguous color")
    return matches[0]


def features(image):
    # Exact sufficient statistics for per-pixel attention with identical RGB keys.
    bgr,z,k = image
    v,u = np.where(np.isfinite(z)&(z>.1)&(z<1.2))
    rgb,idx,count = np.unique(bgr[v,u,::-1],axis=0,return_counts=True,return_inverse=True)
    idx = idx.ravel()
    x = (u-k[0][2])*z[v,u]/k[0][0]
    y = (k[1][2]-v)*z[v,u]/k[1][1]
    xy = np.column_stack([np.bincount(idx,weights=w)/count for w in (x,y)])
    return rgb/255.,np.log(count),xy


def predict(model,features,prompt,pos):
    rgb,log_count,xy = features
    query = model["queries"][token_id(prompt)]
    scores = log_count-model["scale"]*np.square(rgb-query).sum(axis=1)
    prob = np.exp(scores-scores.max())
    diff = np.r_[prob@xy/prob.sum(),model["height"]]-pos
    return diff*min(model["gain"],.017/max(1e-9,np.linalg.norm(diff)))
