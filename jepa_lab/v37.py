"""Residual 6-DoF filtering, predicted contact, and budgeted local repair."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .features_v37 import features
from .net_v37 import Dynamics
from .protocol_v37 import checkpoint
from .v36 import LearnedServo


def load(round_id):
    blob = torch.load(checkpoint(round_id),map_location="cpu",weights_only=True)
    net = Dynamics(len(blob["net"]["mu"]))
    net.load_state_dict(blob["net"])
    return net.eval()


def reserve(ops):
    return sum(80 if op in ("turnon","close","push","open") else 107 for op in ops)


def can_repeat(remaining,ops,cost=95):
    return remaining>=reserve(ops)+cost


def filtered(track,residual):
    dx = np.clip(residual[:3]*.08,-.12,.12)
    omega = np.clip(residual[3:]*.5,-.55,.55)
    return track.pos+.65*dx,Rotation.from_rotvec(.55*omega).as_matrix()@track.rot


class DynamicServo(LearnedServo):
    def __init__(self,bank,language,arm,visual,detector,predictor,model,budget):
        super().__init__(bank,language,arm,visual,detector,predictor)
        self.net = model
        self.budget = budget
        self.ops = [s[0]["op"] for s in self.views]
        self.events = []
        self.accepted = set()
        self.repaired = set()
        self.counts.update(pose_updates=0,support_wait=0,corrected=0,active=0,
                           blocked=0,replan=0,subgoal_checks=0,fast=0)
        self.bad = self.extra = 0
        self.estimate_pose = None

    def allowed(self,cost=95):
        return self.arm=="no_plan" or can_repeat(self.budget-self.step,self.ops[self.slot+1:],cost)

    def retry(self):
        if len(self.ops)>1 and not self.allowed():
            self.counts["blocked"] += 1
            return False
        return super().retry()

    def estimate(self):
        prior = super().estimate()
        if self.arm=="no_support":
            return prior
        # Keep physical evidence bounded on unsupported surfaces.
        readiness = self.support*np.exp(-abs(self.gap)/.06)
        return float(.55*prior+.30*self.stability+.10*readiness+.05*self.grip)

    def relocalize(self,rgb):
        super().relocalize(rgb)
        if self.arm!="no_correct" and self.attempts and not self.pose["drawer"]:
            self.pose["grasp"] = self.pose["grasp"]+np.clip(self.fix,-.018,.018)
            self.counts["corrected"] += 1

    @torch.no_grad()
    def control(self,p,images,dual):
        j,phase,age = self.slot,self.phase,self.age
        multi = len(self.ops)>1
        residual,q,y,c = self.net(torch.as_tensor(features(self,p),dtype=torch.float32))
        self.grip,self.support,self.completion = q[:3].sigmoid().tolist()
        self.gap = float(q[3]*.08)
        self.stability = float(y.sigmoid().item())
        self.fix = .04*c.numpy()
        tr = self.tracks[j]
        self.estimate_pose = (tr.pos.copy(),tr.rot.copy())
        if self.arm!="no_pose" and phase in ("lift","carry","place","release","retract","pull"):
            self.estimate_pose = filtered(tr,residual.numpy())
            self.counts["pose_updates"] += 1
            if phase=="carry" and age>=6 and self.grip>.5:
                dx = self.estimate_pose[0][:2]-tr.pos[:2]
                self.offset[:2] -= .08*np.clip(dx,-.012,.012)
        if self.arm!="no_correct" and phase=="carry":
            width = abs(float(p[7]-p[8]))
            dropped = width>.057 or (width<.004 and self.grip<.18 and "bowl" not in self.language)
            self.bad = self.bad+1 if dropped else 0
            if self.bad>=2 and self.allowed() and self.retry():
                self.counts["active"] += 1
                self.events.append([self.step,j,"regrasp",self.budget-self.step,self.grip])
                dual = None
        else:
            self.bad = 0
        if self.arm!="no_support" and phase=="place":
            if (self.stable>=2 and self.support<.35 and self.gap>.025 and
                    self.extra<3 and age<29 and self.allowed(15)):
                self.stable = 1
                self.extra += 1
                self.counts["support_wait"] += 1
        else:
            self.extra = 0

        # Multi-object placements on different supports do not share a basket offset.
        split = multi and phase in ("carry","place") and "basket" not in self.language
        if split:
            old_dest = self.pose["dest"]
            self.pose["dest"] = old_dest+np.array([.032 if j==0 else -.032,0.,0.])
        try:
            action = super().control(p,images,dual)
        finally:
            if split:
                self.initial[j]["dest"] = old_dest
                if self.slot==j:
                    self.pose["dest"] = old_dest
        if self.arm!="no_plan" and multi:
            remaining = self.budget-self.step
            if (self.slot==j and self.phase=="place" and self.age>18 and
                remaining<reserve(self.ops[j+1:])+28):
                self.age = 31
                self.counts["fast"] += 1
            if j!=self.slot or (phase=="retract" and self.phase=="done"):
                self.counts["subgoal_checks"] += 1
                self.events.append([self.step,j,"check",remaining,self.completion])
                if self.completion>=.55:
                    self.accepted.add(j)
                # Avoid replaying completed downstream stages. Retry a visibly missed
                # pick only when there is time for both this and subsequent operations.
                elif (self.arm!="no_correct" and self.ops[j] in ("in","on") and
                      j not in self.repaired and self.found[j] is not None and
                      can_repeat(remaining,self.ops[j+1:]) and
                      np.linalg.norm(self.found[j][:2]-self.initial[j]["dest"][:2])>.09):
                    self.repaired.add(j)
                    self.slot = j
                    self.pose = self.initial[j].copy()
                    self.attempts = 1
                    self.relocalize(images[0])
                    self.enter("approach")
                    self.counts["replan"] += 1
                    self.events.append([self.step,j,"repeat",remaining,self.completion])
        return action
