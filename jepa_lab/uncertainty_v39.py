"""Calibrated classifier and paired ensemble intervention tests."""
import torch
from .models_v38 import World
from .protocol_v39 import WEIGHTS


def restore(weights):
    net = World()
    net.load_state_dict(weights)
    return net.eval()


class Committee:
    def __init__(self,artifact,hard=True):
        self.members = [restore(w) for w in artifact["ensemble"]]
        self.heads = self.members if hard else [restore(w) for w in artifact["baseline"]]
        self.cal = artifact["stats"]["ensemble" if hard else "baseline"]
        self.threshold = artifact["stats"]["ensemble"]["threshold"]

    def encode(self,x):
        return [m.encode(x) for m in self.heads]

    def classifier(self,z):
        return torch.stack([m.classifier(h) for m,h in zip(self.heads,z)]).mean(0)

    def verify(self,z):
        logits = torch.stack([m.verify(h) for m,h in zip(self.heads,z)]).mean(0)
        return (logits+self.cal["bias"])/self.cal["temp"]

    def rollout(self,x,a):
        return torch.stack([m.rollout(x,a) for m in self.members]).mean(0)


def load39():
    artifact = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    return Committee(artifact),Committee(artifact,False)


def permit(gains,spread,threshold,contact):
    # Positive margin after one standard deviation, in accumulated metres.
    floor = .0035 if contact else .0015
    return (spread<=threshold and float(gains.mean()-gains.std(unbiased=False))>floor
            and float(gains.min())>0)


@torch.no_grad()
def choose(world,x,sequence,targets,pressure,contact,ungated):
    gains = x.new_tensor([1.,.68,1.17])
    sims = [x.repeat(3,1) for _ in world.members]
    costs = x.new_tensor([0.,.004,.006]).repeat(len(sims),1)
    spread = x.new_zeros(3)
    for k,command in enumerate(sequence):
        a = torch.as_tensor(command,dtype=x.dtype).repeat(3,1)
        a[:,:3] *= gains[:,None]
        sims = [net.rollout(s,a.clamp(-1,1)) for net,s in zip(world.members,sims)]
        pred = torch.stack(sims)
        spread = torch.maximum(spread,pred[:,:,[0,1,2,6,7,8]].std(0,unbiased=False).norm(dim=-1)
                               *1000/(k+1)**.5)
        costs += (pred[:,:,:3]-torch.as_tensor(targets[k],dtype=x.dtype)).norm(dim=-1)*(1+pressure)
        z = world.encode(pred)
        costs += .01*(world.classifier(z).softmax(-1)[:,:,1:5].sum(-1)-world.verify(z).sigmoid().squeeze(-1))
    idx = int(costs.mean(0).argmin())
    bound = float(spread[idx])
    allow = idx!=0 and (ungated or permit(costs[:,0]-costs[:,idx],bound,world.threshold,contact))
    return float(gains[idx]) if allow else 1.,idx!=0,bound
