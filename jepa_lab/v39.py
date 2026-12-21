"""Uncertainty-aware dispatch, physical constraints and multi-stage reacquisition."""
import numpy as np
import torch
from .v38 import Hierarchy
from .uncertainty_v39 import choose
from .mechanisms_v39 import constrain, consensus
from .regrasp_v37 import candidates, noun, choose as pickup
from .v36 import recover


class Adaptive(Hierarchy):
    def __init__(self,*args,committees):
        super().__init__(*args)
        self.world = committees[int(self.arm=="no_hard")]
        self.recovery = self.arm not in ("no_recovery","slip_no_recovery")
        self.gated = self.arm!="ungated"
        self.counts.update(proposed=0,rejected=0,macro_rejected=0,axis=0,
                           scans=0,consensus=0,second_pass=0,stage_return=0)
        self.uncertainties = []
        self.search = None
        self.visited = set()
        self.checkpoint_slot = None
        if len(self.ops)==1 and self.ops[0]=="open":
            # Use measured progress for a single prismatic joint.
            self.specialized = False

    def choose_gain(self,x,sequence,targets):
        if self.arm=="no_mpc":
            return 1.
        self.counts["mpc_calls"] += 1
        contact = self.phase in ("place","descend","insert","push","rotate","pull")
        gain,proposed,bound = choose(self.world,x,sequence,targets,float(self.slot_budget<50),
                                    contact,not self.gated)
        self.uncertainties.append(bound)
        self.counts["proposed"] += int(proposed)
        self.counts["rejected"] += int(proposed and gain==1.)
        self.counts["mpc_change"] += int(gain!=1.)
        return gain

    def macro(self,x,nominal,j):
        if self.arm=="no_mpc":
            return super().macro(x,nominal,j)
        retry = (self.verdict<.2 and self.failure in (1,2,3,4)
                 and self.attempts==0 and self.allowed(max(80,int(.85*self.durations[j]))))
        default = 2 if retry else 0
        self.counts["macro_calls"] += 1
        actions = x.new_zeros(3,7)
        actions[:,6] = -1.
        actions[0] = torch.as_tensor(nominal,dtype=x.dtype)
        actions[2,2] = .45
        if j+1<len(self.skills):
            delta = self.initial[j+1]["center"]-self.initial[j]["center"]-x[:3].numpy()
            actions[0,:3] = torch.as_tensor(np.clip(delta*2,-.5,.5))
            actions[0,2] = .4
        predictions = []
        for net in self.world.members:
            sim = x.repeat(3,1)
            for _ in range(6):
                sim = net.rollout(sim,actions)
            predictions.append(sim)
        sim = torch.stack(predictions)
        z = self.world.encode(sim)
        costs = (.5*self.world.classifier(z).softmax(-1)[:,:,1:5].sum(-1)
                 -self.world.verify(z).sigmoid().squeeze(-1)
                 +(sim[:,:,9:12]-x[9:12]).norm(dim=-1)+x.new_tensor([0.,.04,.15]))
        if retry:
            costs[:,2] -= .3*self.risk
        else:
            costs[:,2] = torch.inf
        if self.waited>=4 or self.slot_budget<8:
            costs[:,1] = torch.inf
        best = int(costs.mean(0).argmin())
        if best!=default and self.gated:
            delta = costs[:,default]-costs[:,best]
            sigma = sim[:,best,[0,1,2,6,7,8]].std(0,unbiased=False).norm()*1000/np.sqrt(6.)
            if sigma>self.world.threshold or delta.min()<.02:
                self.counts["macro_rejected"] += 1
                return default
        return best

    def needs_views(self):
        return (super().needs_views() or self.search is not None or
                (self.recovery and self.specialized and self.phase=="done" and self.checkpoint_slot is None
                 and len(self.ops)>1 and self.budget-self.step>100))

    def locate(self,frames,j,guess):
        origin = self.initial[j]
        found = candidates(self.predictor.maps(frames),noun(self.names[j]),self.cams,origin["center"][2])
        other = [o["center"] for i,o in enumerate(self.initial) if i!=j]
        point = pickup(found,guess,origin["dest"],other)
        if point is None:
            matches = recover(frames,self.cams,self.memory,[o["center"] for o in self.initial])
            if matches[j] is not None:
                point = pickup([(1.,matches[j])],guess,origin["dest"],other)
        self.counts["scans"] += 1
        return point

    def reset_source(self,j,point):
        orig = self.initial[j]
        self.initial[j] = dict(orig,center=point,grasp=orig["grasp"]+point-orig["center"])
        self.pose = self.initial[j].copy()
        self.tracks[j].pos = point.copy()
        self.found[j] = point.copy()

    def rescan(self,frames):
        j,guess,n,previous = self.search
        if j!=self.slot or self.phase!="retry":
            self.search = None
            return
        n += 1
        if n in (4,7,9):
            point = self.locate(frames,j,guess)
            match = consensus(previous,point)
            if match is not None:
                self.counts["consensus"] += 1
                self.reset_source(j,match)
                self.search = self.last_loss = None
                return
            if n==7:
                self.counts["second_pass"] += 1
            previous = point
        self.search = (j,guess,n,previous) if n<9 else None

    def revisit(self,frames):
        # Revisit at most one earlier missed pick. Never replay downstream successes.
        self.checkpoint_slot = -1
        for j in range(len(self.ops)):
            if self.ops[j] not in ("on","in") or j in self.visited:
                continue
            if self.budget-self.step<self.durations[j]+10:
                continue
            x = self.locate(frames,j,self.initial[j]["center"])
            if x is None or np.linalg.norm(x-self.initial[j]["center"])>.06:
                continue
            if not any(k==j and v<.3 for _,k,_,v,_ in self.log):
                continue
            self.visited.add(j)
            self.checkpoint_slot = self.slot = j
            self.reset_source(j,x)
            self.attempts = self.cursor = self.waited = 0
            self.counts["stage_return"] += 1
            self.enter("approach")
            break

    def advance(self,j):
        if self.checkpoint_slot==j:
            self.enter("done")
            self.checkpoint_slot = -1
        else:
            super().advance(j)

    @torch.no_grad()
    def control(self,p,images,dual):
        if self.recovery and self.search is not None:
            self.rescan(images)
        if (self.recovery and self.phase=="done" and self.checkpoint_slot is None and
            self.specialized and len(self.ops)>1 and images is not None and self.budget-self.step>100):
            self.revisit(images)
        j,phase,t = self.slot,self.phase,self.cursor
        # Do not overwrite temporal consensus with the inherited single-frame search.
        if self.specialized and self.recovery and self.pause==1 and self.ops[j] in ("on","in"):
            images = None
        action = super().control(p,images,dual)
        if self.recovery and self.phase=="retry" and phase!="retry" and self.slot==j and self.ops[j] in ("on","in"):
            self.last_loss = None
            self.search = (j,p[:3]-self.offset,0,None)
        if self.arm!="no_axis" and self.phase!="done" and self.slot==j:
            ref = p[:3]
            if self.specialized and t<len(self.skills[j]["phase"]):
                ref = self.reference(self.skills[j],t)
            elif self.initial[j]["drawer"]:
                ref = self.pose["grasp"]
            updated = constrain(self.ops[j],self.phase,self.initial[j],p[:3],action,ref)
            if updated is not None:
                self.counts["axis"] += 1
                action = updated
        return action
