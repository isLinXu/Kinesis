"""RGB-D / token / proprioception to bounded Cartesian and gripper actions."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .interaction import program
from .multitask import COLORS, STAGES
from .visual_pick import Blocked
from .vla_geometry import COLORS as RGB

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase20"


def pixels(rgb, depth):
    # Keep all points on the tabletop object plane, without a target mask.
    v, u = np.where(abs(depth.astype(float)-940) <= 2)
    if not 10 <= len(v) <= 256:
        raise Blocked("invalid_surface")
    z = depth[v,u]/1000.
    pts = np.zeros((256, 6), dtype=np.float32)
    pts[:len(v)] = np.c_[rgb[v,u]/255., (4*u-152)*z/268, (96-3*v)*z/268, z]
    return pts


def tokens(clause):
    (_, color, intent), = program(clause)
    return COLORS.index(color), intent


def destination_context(phase, intent):
    # Reaching, lifting and returning home should generalize across destinations.
    return torch.where((phase>=4)&(phase<=7), intent, 4)


class DirectPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        # Language queries initialized from the simulator palette, updated by action loss.
        self.query = nn.Parameter(torch.tensor([[.89,.27,.33],[.28,.54,.94],[.21,.85,.64]]))
        self.source = nn.Parameter(torch.ones(10, 5, 1))
        self.bias = nn.Parameter(torch.zeros(10, 5, 3))
        self.gain = nn.Parameter(torch.tensor([.7, .005]))
        self.grip = nn.Linear(17, 3)
        self.shape = nn.Sequential(nn.Linear(5, 24), nn.Tanh(), nn.Linear(24, 2), nn.Tanh())

    def encode(self, pts, color):
        diff = pts[:,:,:3] - self.query[color,None]
        score = (-32*diff.square().sum(-1)).masked_fill(pts[:,:,5] == 0, -1e6)
        weights = score.softmax(1)
        xy = pts[:,:,3:5]
        center = (weights[:,:,None]*xy).sum(1)
        x, y = ((xy-center[:,None])*32).unbind(-1)
        feats = torch.stack([x*x, y*y, x*y, x**3, y**3], -1)
        offset = .01*self.shape((feats*weights[:,:,None]).sum(1))
        return center, offset

    def forward(self, pts, text, index, state, phase):
        center, offset = self.encode(pts, text[:,0])
        task = destination_context(phase, text[index,1])
        fusion = self.source[phase,task]*center[index] + offset[index]*(phase<8)[:,None]
        latent = self.bias[phase,task] + nn.functional.pad(fusion, (0,1))
        raw = self.gain[0]*(latent-state[:,:3])-self.gain[1]*state[:,3:6]
        limit = torch.where((phase>=3)&(phase<=5), .014, .017)[:,None]
        move = raw*(limit/raw.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp_max(1.)
        grip = self.grip(torch.cat([nn.functional.one_hot(phase,10).float(),
                                    state[:,6:7], torch.log1p(state[:,7:11].abs()), fusion], 1))
        return move, grip, latent


class DirectActor:
    def __init__(self, path=DATA/"direct.npz"):
        self.net = DirectPolicy()
        with np.load(path, allow_pickle=False) as a:
            self.net.load_state_dict({k:torch.from_numpy(a[k]) for k in a.files})
        self.net.eval()
        self.calls = 0

    @torch.inference_mode()
    def act(self, frame, clause, proprio, stage, recovering, first):
        if stage=="approach" and first:
            self.pts = torch.from_numpy(pixels(*frame[1:]))[None]
            self.color, self.task = tokens(clause)
            # Presence uses calibrated camera colors. Learned queries are not RGB values.
            reference = torch.tensor(RGB[COLORS[self.color]])/255.
            distance = (self.pts[0,:,:3]-reference).norm(dim=-1)
            if (distance < .2).sum() < 10:
                raise Blocked("target_unseen")
        # A failed grasp must retreat at the source, like an in-place inspection.
        text = torch.tensor([[self.color, 4 if recovering else self.task]])
        phase = torch.tensor([STAGES.index(stage)])
        move, grip, latent = self.net(self.pts, text, torch.tensor([0]),
                                      torch.from_numpy(proprio)[None], phase)
        self.calls += 1
        return np.r_[move[0].numpy(), int(grip.argmax())-1], latent[0].tolist()
