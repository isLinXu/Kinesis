"""Phase-dependent object dynamics and contact recovery for the LIBERO benchmark."""
import torch
from torch import nn
from .protocol_v33 import checkpoint
from .v32 import mlp, pool, KINDS, dynamics_input, uncertainty

PHASES = ("approach", "grasp", "carry", "place", "release", "engage", "pull")
LABEL = {"descend":"approach","lift":"carry","transit":"carry","retract":"release",
         "done":"release"}


def phase_id(name):
    return PHASES.index(LABEL.get(name,name))


def context(h,z,p,touch,drawer):
    return torch.cat([h,z*.4,p[:,:9]*4,touch*4,drawer*6],1)


def gate(cost, spread, limit, phase, confidence, adaptive):
    if not torch.isfinite(cost).all() or not torch.isfinite(spread).all():
        return 0,"nonfinite"
    idx = int(cost.mean(0).argmin())
    if not idx:
        return 0,"best_policy"
    gain = cost[:,0]-cost[:,idx]
    margin = .012
    if adaptive:
        if confidence<.40:
            return 0,"ambiguous"
        margin *= {"approach":.7,"grasp":1.4,"carry":1.2,"place":.8,
                   "release":1.6,"engage":1.3,"pull":1.5}[phase] / max(.6,confidence)
    if float(spread[[0,idx]].max())>float(limit):
        return 0,"uncertain"
    if gain.min()<=0 or gain.mean()<margin+gain.std(unbiased=False):
        return 0,"weak_gain"
    return idx,"intervene"


def recover(memory, touch, phase, drawer, enabled):
    """Bounded realignment retries, separate from the drawer pull controller."""
    if not enabled:
        return None
    if all(touch):
        memory["held"] = True
    if any(touch) or phase=="release":
        memory.update(missing=0,retry=0)
        if phase=="release":
            memory["held"] = False
        return None
    if memory.get("cooldown",0):
        memory["cooldown"] -= 1
        return None
    missing = memory.get("closed",False) and phase in ("carry","grasp","pull","engage","place")
    memory["missing"] = memory.get("missing",0)+1 if missing else 0
    delay = 5 if drawer else (2 if memory.get("held") else 3)
    if memory["missing"]>=delay and memory.get("attempts",0)<2:
        memory.update(retry=3,missing=0,held=False,attempts=memory.get("attempts",0)+1)
    if not memory.get("retry"):
        return None
    memory["retry"] -= 1
    if not memory["retry"]:
        memory["cooldown"] = 5
    return ("close","align","clear")[memory["retry"]]


def candidates(a, obj, drawer):
    extra = a.expand(3,-1,-1).clone()
    # Estimated source relative to wrist, destination relative to source, in decimeters.
    extra[0,:,:3] = (obj[:3]*.55).clamp(-.30,.30)
    extra[1,:,:2] = (obj[3:5]*.55).clamp(-.35,.35)
    extra[1,:,6] = 1
    extra[2,:,:2] *= .2
    extra[2,:,2] = -.08
    extra[2,2:,6] = -1
    if drawer:
        extra[1,:,2] = 0
        extra[2,:,6] = 1
    return torch.cat([pool(a),extra]).clamp(-1,1)


def object_cost(pred, obj, prior, actions, goal, phase, drawer, held):
    # Ensemble output is object displacement / 50 mm, travel / 50 mm, two contacts.
    delta = pred[:,:,:3]
    dist = obj[3:6]*2-delta
    approach = obj[:3]*2+delta-prior[:,:3]
    contact = pred[:,:,4:].mean(-1)
    cost = .45*(prior[:,:3]-goal[:,:3]).square().sum(1)
    cost = cost + .16*(actions-actions[:1]).square().mean((1,2))
    opening = (actions[:,:,6]<0).float().mean(1)
    if phase in ("approach","grasp","engage"):
        cost = cost + .09*approach.square().sum(2)
        if phase=="grasp":
            cost = cost + .5*opening-.20*contact
    elif drawer and phase=="pull":
        cost = cost - .7*pred[:,:,3] - .35*contact + opening
    elif phase in ("carry","place"):
        cost = cost + .14*dist[:,:,:2].square().sum(2)-.22*contact
        if phase=="place":
            cost = cost + .08*dist[:,:,2].square()
        if held:
            cost = cost + .7*opening
    else:
        cost = cost + .35*contact-.35*opening
    if not drawer and phase not in ("place","release"):
        cost[:,19:21] += .8
        cost[:,-1] += .8
    return cost


class Policy(nn.Module):
    def __init__(self, contact_scaling=False):
        super().__init__()
        self.contact_scaling = contact_scaling
        self.encoder = nn.Sequential(nn.Linear(652,192),nn.LayerNorm(192),nn.SiLU())
        self.state = nn.Linear(192,7)
        self.phase = nn.Linear(192,len(PHASES))
        self.residual = mlp(206,28)
        self.world = nn.ModuleList([mlp(688,6) for _ in range(3)])
        self.register_buffer("limits",torch.ones(len(PHASES)+1))

    def infer(self,x):
        h = self.encoder(x)
        obj, logits = self.state(h), self.phase(h)
        aux = torch.cat([obj,logits.softmax(1)*3],1)
        return obj,logits,self.residual(torch.cat([h,aux],1)).view(-1,4,7),aux

    def predict(self,dynamics,aux):
        x = torch.cat([dynamics,aux],1)
        raw = torch.stack([net(x) for net in self.world])
        contact = raw[:,:,4:].sigmoid()
        motion = raw[:,:,:4]
        if self.contact_scaling:
            # Blend toward persistence without current or predicted finger contact.
            touch = dynamics[:,-2:].amax(1)/3
            support = torch.maximum(touch,contact.amax(2))
            motion = motion*(.05+.95*support[:,:,None])
        return torch.cat([motion,contact],2)

    def plan(self,base,heads,h,z,p,touch,memory,language,arm):
        drawer = "drawer" in language.lower()
        t = h.new_tensor([touch])
        x = context(h,z,torch.as_tensor(p,device=h.device)[None],t,h.new_tensor([[int(drawer)]]))
        obj,logits,res,aux = self.infer(x)
        conf,idx = logits.softmax(1)[0].max(0)
        phase = PHASES[int(idx)]
        if drawer and phase in ("carry","place"):
            phase = "pull"
        if not drawer and phase in ("pull","engage"):
            phase = "grasp"
        retry = recover(memory,touch,phase,drawer,arm!="no_recovery")
        raw = heads.actor(h).view(1,4,7) + (.15 if drawer else .32)*res
        a = raw.clamp(-1,1)
        a[:,:,6] = torch.where(raw[:,:,6]>=0,1.,-1.)
        if all(touch) and phase in ("carry","place","pull"):
            a[:,:,6] = 1
        if drawer and phase=="pull" and any(touch):
            a[:,:,:2] = .6*a[:,:,:2]+.4*obj[0,3:5].clamp(-.6,.6)
            a[:,:,6] = 1
        if retry:
            a[:,:,6] = 1 if retry=="close" else -1
            a[:,:,:3] = 0
            if retry=="clear":
                a[:,:,2] = .04 if drawer else .2
            elif retry=="align":
                a[:,:,:3] = (.7*obj[0,:3]).clamp(-.32,.32)
        acts = candidates(a,obj[0],drawer)
        n = len(acts)
        dy,prior = dynamics_input(base,heads,h.expand(n,-1),z.expand(n,-1),acts,t.expand(n,-1))
        pred = self.predict(dy,aux.expand(n,-1))
        spread = uncertainty(pred)
        cost = object_cost(pred,obj[0],prior,acts,heads.goal(h),phase,drawer,all(touch))
        adaptive = arm!="fixed"
        if retry or arm=="direct":
            i,reason = 0,"recover" if retry else "direct"
        else:
            limit = self.limits[PHASES.index(phase) if adaptive else -1]
            i,reason = gate(cost,spread,limit,phase,float(conf),adaptive)
        memory["closed"] = bool(acts[i,-1,6]>0)
        return acts[i],dict(phase=phase,choice=(KINDS+["align","transport","lower"])[i],
                            reason=reason,retry=retry,uncertainty=float(spread[i]),
                            motion=(pred[:,i,:3].mean(0)*.05).cpu().numpy())


def load(rnd,lab):
    blob = torch.load(checkpoint(rnd),map_location="cpu",weights_only=True)
    if blob["base"]!=lab.digest or blob["round"]!=rnd:
        raise ValueError("Unexpected base or round")
    policy = Policy(contact_scaling=rnd>1)
    policy.load_state_dict(blob["model"])
    return policy.eval().to(lab.device)
