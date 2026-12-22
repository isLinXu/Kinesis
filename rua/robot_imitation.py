"""Offline RGB pair + instruction + causal proprioception to native action chunks."""
import re
import zlib
import numpy as np
import torch
from torch import nn


def instruction(text):
    pieces = re.findall(r"[a-z0-9]+",text.lower())
    terms = pieces + [a+" "+b for a,b in zip(pieces,pieces[1:])]
    if not terms:
        raise ValueError("empty command")
    vec = np.zeros(256,dtype="f")
    for term in terms:
        vec[zlib.crc32(term.encode())%256] += 1
    return vec/np.linalg.norm(vec)


class RobotPolicy(nn.Module):
    """Each robot has its own normalization and output convention."""
    def __init__(self, domains=4):
        super().__init__()
        self.vision = nn.Sequential(nn.Linear(384,96),nn.SiLU(),nn.Linear(96,64))
        self.language = nn.Sequential(nn.Linear(256,48),nn.SiLU())
        self.body = nn.Sequential(nn.Linear(48,64),nn.SiLU())
        self.robot = nn.Embedding(domains,16)
        self.fuse = nn.Sequential(nn.Linear(192,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU())
        self.head = nn.Linear(96,domains*22)

    def forward(self, rgb, language, state, robot):
        visual = self.vision(rgb.reshape(len(rgb),-1).float()/127.5-1)
        x = torch.cat((visual,self.language(language),self.body(state),self.robot(robot)),1)
        out = self.head(self.fuse(x)).view(len(x),-1,22)[torch.arange(len(x)),robot]
        return out[:,:21].reshape(-1,3,7),out[:,21]


class OfflinePredictor:
    """Evaluate a recorded frame, returning dataset coordinates only. No execution path."""
    def __init__(self,root):
        import json
        self.stats = json.loads((root/"normalization.json").read_text())
        self.model = RobotPolicy(len(self.stats))
        with np.load(root/"robot.npz",allow_pickle=False) as data:
            self.model.load_state_dict({k:torch.from_numpy(data[k]) for k in data.files})
        self.model.eval()

    @torch.inference_mode()
    def predict(self,name,frames,text,current,previous=None):
        norm = self.stats[name]
        if frames.shape!=(2,24,24,3) or frames.dtype!=np.uint8:
            raise ValueError("expected two paired RGB frames")
        width = norm["state_dim"]
        state = np.asarray(current,dtype="f")
        prior = state if previous is None else np.asarray(previous,dtype="f")
        if state.shape!=(width,) or prior.shape!=state.shape or not np.isfinite([prior,state]).all():
            raise ValueError("invalid recorded state")
        image = frames.reshape(2,8,3,8,3,3).mean((2,4)).astype("u1")
        vec = np.pad(np.r_[state,state-prior],(0,48-width*2))
        body = ((vec-np.array(norm["state_mean"],dtype="f"))/
                np.array(norm["state_std"],dtype="f")).clip(-8,8)
        pred,stop = self.model(torch.from_numpy(image[None]),torch.from_numpy(instruction(text)[None]),
                               torch.from_numpy(body[None]),torch.tensor([norm["domain_id"]]))
        return dict(action=pred[0].numpy()*norm["action_std"]+norm["action_mean"],
                    end_score=float(stop.sigmoid()[0]),motion_authorized=False)
