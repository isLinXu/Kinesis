"""Offline calibrated-time motion forecasting with paired RGB detail features."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch
from torch import nn
from .detail import patches
from .aligned_vla import SCALE
from .robot_imitation import instruction

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase24"


class DetailNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(1024,48),nn.LayerNorm(48),nn.SiLU())
        self.language = nn.Linear(256,32)
        self.body = nn.Linear(48,48)
        self.fusion = nn.Sequential(nn.Linear(176,96),nn.SiLU(),nn.Linear(96,64),nn.SiLU())
        self.motion = nn.Linear(64,6)
        self.native = nn.Linear(70,7)

    def forward(self,images,language,state):
        v = self.view(images.reshape(-1,1024)).reshape(len(state),96)
        z = self.fusion(torch.cat((v,self.language(language),self.body(state)),1))
        m = self.motion(z)
        return torch.cat((m,self.native(torch.cat((z,m),1))),1)


def load_model(path,digest):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError("weight mismatch")
    net = DetailNet()
    with np.load(path,allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    return net.eval()


class Forecast:
    def __init__(self,name,root=DATA):
        meta = json.loads((root/"models.json").read_text())
        self.cfg = meta["domains"][name]
        self.models = [load_model(root/f,meta["weights"][f]) for f in self.cfg["selected"]]

    @torch.inference_mode()
    def predict(self,frames,text,state,previous=None):
        cfg = self.cfg
        if frames.shape!=(2,96,96,3) or frames.dtype!=np.uint8:
            raise ValueError("expected paired RGB")
        x = np.asarray(state,dtype="f")
        prev = x if previous is None else np.asarray(previous,dtype="f")
        if x.shape!=(cfg["dim"],) or prev.shape!=x.shape or not np.isfinite([x,prev]).all():
            raise ValueError("invalid state")
        raw = np.stack([patches(v) for v in frames]).astype("f")
        vision = (raw-np.array(cfg["mean"],"f"))/np.array(cfg["std"],"f")
        vec = np.pad(np.r_[x,x-prev],(0,48-2*len(x)))
        body = ((vec-np.array(cfg["state_mean"],"f"))/np.array(cfg["state_std"],"f")).clip(-8,8)
        inputs = [torch.from_numpy(v[None]) for v in (vision,instruction(text),body)]
        y = torch.stack([net(*inputs) for net in self.models]).mean(0)[0].numpy()
        if not np.isfinite(y).all():
            raise ValueError("nonfinite prediction")
        return dict(body_delta=y[:6]*SCALE,action=y[6:]*cfg["action_std"]+cfg["action_mean"],
                    motion_authorized=False)


SLICES = (slice(0,3),slice(3,6),slice(6,13))


def blend(base,new,weights):
    if len(weights)!=3 or any(w not in (0,.25,.5,.75,1) for w in weights):
        raise ValueError("bad fusion weights")
    result = base.copy()
    for part,w in zip(SLICES,weights):
        result[...,part] += w*(new[...,part]-base[...,part])
    return result


class Shadow:
    """Observe a single ordered episode. No driver or hardware bridge."""
    def __init__(self,name,root=DATA):
        from .aligned_vla import CalibratedPredictor
        self.name = name
        self.prior = CalibratedPredictor()
        self.detail = Forecast(name,root)
        meta = json.loads((root/"fusion.json").read_text())
        self.cfg = meta["domains"][name]
        if (self.prior.checkpoint!=meta["prior"] or self.cfg["rotation_gain"]!=self.prior.gains[name]
                or hashlib.sha256((root/"models.json").read_bytes()).hexdigest()!=meta["models"]):
            raise ValueError("stale fusion metadata")
        self.reset()

    def reset(self):
        self.last = self.prev = None

    def observe(self,timestamp,frames,preview,text,state):
        from scipy.spatial.transform import Rotation
        from .aligned_vla import poses
        stop = dict(motion_authorized=False)
        if not np.isfinite(timestamp) or (self.last is not None and timestamp<=self.last):
            self.prev = None
            return dict(stop,status="stale")
        gap = self.last is not None and abs((timestamp-self.last)*self.cfg["fps"]-1)>.1
        self.last = timestamp
        if frames is None or preview is None or gap:
            self.prev = None
            return dict(stop,status="lost")
        old,self.prev = self.prev,None
        x = np.asarray(state,dtype="f")
        if x.shape!=(self.detail.cfg["dim"],) or not np.isfinite(x).all() or not x.any():
            return dict(stop,status="invalid_state")
        if self.name=="austin_buds_dataset" and not x[8:].any():
            return dict(stop,status="invalid_state")
        p,r = poses(self.name,x[None])
        fine = self.detail.predict(frames,text,x,old)
        base = self.prior.predict(self.name,preview,text,x,old)
        value = blend(np.r_[base["body_delta"],base["action"][0]],
                      np.r_[fine["body_delta"],fine["action"]],self.cfg["weights"])
        self.prev = x.copy()
        if old is None:
            return dict(stop,status="warming")
        pose = np.eye(4)
        pose[:3,3] = p[0]+r[0]@value[:3]
        pose[:3,:3] = r[0]@Rotation.from_rotvec(value[3:6]).as_matrix()
        return dict(stop,status="forecast",pose=pose,body_delta=value[:6],action=value[6:])
