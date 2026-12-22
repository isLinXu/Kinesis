"""CPU multimodal action network. Only numeric arrays are loaded at inference."""
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from .interaction_data import DATA
from .interaction import program
from .multitask import STAGES,COLORS,TASKS
from .vla_geometry import COLORS as RGB
from .visual_pick import Blocked


@lru_cache(maxsize=128)
def words(text):
    _,color,task = program(text)[0]
    return np.r_[np.eye(3)[COLORS.index(color)],np.eye(5)[task]].astype(np.float32)


def images(rgb,depth):
    pixels = np.concatenate([rgb.astype(np.float32)/255.,
                             np.clip((1000.-depth.astype(np.float32))/200.,-1,1)[...,None]],axis=-1)
    return pixels.reshape(-1,16,4,19,4,4).mean((2,4)).transpose(0,3,1,2).copy()


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(nn.Conv2d(4,8,3,stride=2),nn.SiLU(),
                                    nn.Conv2d(8,12,3,stride=2),nn.SiLU(),
                                    nn.Flatten(),nn.Linear(144,24),nn.Tanh())
        self.language = nn.Sequential(nn.Linear(8,16),nn.Tanh())
        self.query = nn.Linear(16,16)
        self.region = nn.Linear(3,16)
        self.intent = nn.Linear(16,5)
        self.body = nn.Sequential(nn.Linear(14,24),nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(74,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
        self.control = nn.Linear(48,6)
        self.locate = nn.Linear(48,2)

    def route(self,text,regions):
        lang = self.language(text)
        attention = self.query(lang)@self.region(regions).T
        return attention,self.intent(lang)

    def forward(self,image,text,state,stage):
        phase = nn.functional.one_hot(stage,10).float()
        obs = torch.cat([state[:,:6]*2,state[:,6:7],torch.log1p(state[:,7:11].abs())/4,
                         state[:,11:]*3],1)
        features = self.fuse(torch.cat([self.camera(image),self.language(text),self.body(obs),phase*4],1))
        y = self.control(features)
        # Equivariant translation head with learned position and velocity gains.
        gain = .45+.65*y[:,:1].sigmoid()
        damping = .25*y[:,1:2].sigmoid()
        move = gain*(state[:,11:]-state[:,:3])-.04*damping*state[:,3:6]
        limit = torch.where((stage>=3)&(stage<=5),.014,.017)[:,None]
        move = move*torch.clamp(limit/move.norm(dim=1,keepdim=True).clamp_min(1e-9),max=1.)
        return move,y[:,2:5],y[:,5],self.locate(features)


class Actor:
    def __init__(self,path=DATA/"network.npz"):
        self.net = Network()
        with np.load(path,allow_pickle=False) as f:
            self.net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
        self.net.eval()
        self.previous = None
        self.calls = 0

    @torch.inference_mode()
    def select(self,clause,rows):
        candidates = sorted(rows.values(),key=lambda row:row["xy"][0])
        regions = torch.tensor([RGB[r["color"]] for r in candidates],dtype=torch.float32)/255.
        attention,task = self.net.route(torch.from_numpy(words(clause)[None]),regions)
        if not all(float(a.softmax(1).max())>.75 for a in (attention,task)):
            raise Blocked("ambiguous_instruction")
        return candidates[int(attention.argmax())]["color"],int(task.argmax())

    @torch.inference_mode()
    def __call__(self,frame,clause,state,stage):
        if self.previous is not frame:
            self.image = torch.from_numpy(images(frame[1][None],frame[2][None]))
            self.previous = frame
        move,grip,_,_ = self.net(self.image,torch.from_numpy(words(clause)[None]),
                                 torch.from_numpy(state[None]),torch.tensor([STAGES.index(stage)]))
        self.calls += 1
        return np.r_[move[0].numpy(),int(grip[0].argmax())-1]
