"""Shared policy with regularized native actions and validation-only routing."""
import numpy as np
import torch
from .shared_decoder import SharedDecoder
from .aligned_vla import SCALE


def features(state,motion):
    # Proprioceptive history and predicted (never future measured) tool motion.
    return np.c_[state.clip(-5,5),motion.clip(-5,5),np.ones(len(state))]


def fit(x,y,valid,network,labels):
    """Regularized alternatives, selected separately for position, rotation and grip."""
    if x.shape[1]!=55 or len(x)!=len(y) or not len(valid):
        raise ValueError("invalid support")
    weights = []
    for strength in (.01,.2,1.):
        weights.append(np.linalg.solve(x.T@x+np.eye(55)*len(x)*strength,x.T@y))
    candidates = [network,np.zeros_like(network),*[valid@w for w in weights]]
    choices = []
    for sl in (slice(0,3),slice(3,6),slice(6,7)):
        best = np.inf
        for i,a in enumerate(candidates):
            for j,b in enumerate(candidates[:i+1]):
                for t in (0.,.25,.5,.75,1.):
                    err = t*a[:,sl]+(1-t)*b[:,sl]-labels[:,sl]
                    cost = np.mean(err**2)
                    if cost<best:
                        best,choice = cost,[i,j,t]
        choices.append(choice)
    return dict(weights=np.asarray(weights).tolist(),choices=choices)


def apply(adapter,x,network):
    values = [network,np.zeros_like(network),*[x@w for w in np.asarray(adapter["weights"])]]
    result = np.empty_like(network)
    for sl,(i,j,t) in zip((slice(0,3),slice(3,6),slice(6,7)),adapter["choices"],strict=True):
        result[:,sl] = t*values[i][:,sl]+(1-t)*values[j][:,sl]
    return result


class Decoder:
    def __init__(self,bundle,adapters):
        self.names = bundle["names"]
        self.norm = bundle["norm"]
        self.net = SharedDecoder(len(self.names))
        self.net.load_state_dict(bundle["model"])
        self.net.eval()
        self.adapters = adapters

    @torch.inference_mode()
    def normalized(self,name,x):
        if name not in self.names or x.ndim!=2 or x.shape[1]!=944 or not torch.isfinite(x).all():
            raise ValueError("invalid observation")
        motion,native = self.net(x.float(),torch.full((len(x),),self.names.index(name)))
        return motion.numpy(),native.numpy(),features(x[:,896:].numpy(),motion.numpy())

    def predict(self,name,x):
        motion,native,h = self.normalized(name,x)
        values = apply(self.adapters[name],h,native)
        stats = self.norm[name]
        return motion*SCALE,values*stats["action_std"]+stats["action_mean"]


def load(path,config):
    import json
    import hashlib
    spec = json.loads(config.read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest()!=spec["base"]:
        raise ValueError("backbone mismatch")
    bundle = torch.load(path,map_location="cpu",weights_only=True)
    if set(spec["adapters"])!=set(bundle["names"]):
        raise ValueError("missing adapter")
    return Decoder(bundle,spec["adapters"])
