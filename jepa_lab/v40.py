"""Contact-aware skill refinement using RGB, proprioception and language only."""
import numpy as np
import torch
from .contact_v40 import Axis,GAINS
from .mechanisms_v39 import clamp_axis,hinge_step
from .v39 import Adaptive


def prerequisite(op,following):
    return op in ("open","turnon") or (op in ("in","on") and following=="close")


def verified(op,verdict,prob,travel,near):
    if op=="open":
        return travel>.065 or verdict>.65
    if op=="turnon":
        return verdict>.55 or (prob>.65 and travel>.026)
    return near and (verdict>.5 or prob>.65)


class ContactServo(Adaptive):
    def __init__(self,*args,committees,contact,variant):
        super().__init__(*args,committees=committees)
        self.model40 = contact
        self.variant = variant.removeprefix("slip_")
        self.counts.update(axis_fit=0,force_limit=0,rl_changes=0,prechecks=0,denied=0,
                           stage_retry40=0,settle40=0,recover40=0,brake40=0,fallback40=0,align40=0)
        self.preconditions = []
        self.replayed = set()
        self.travel = 0.
        self.axis_fit = Axis()
        self.anchor40 = None
        self.blocked40 = False
        self.align_steps = 0
        self.held_width = None
        self.open_ticks = 0
        self.delay40 = 0
        self.loss_guess = None

    def infer(self,p):
        self.x40 = super().infer(p)
        return self.x40

    def gate(self,j,p,prob):
        op = self.ops[j]
        pose = self.initial[j]
        near = np.linalg.norm(self.tracks[j].pos[:2]-pose["dest"][:2])<.095
        passed = verified(op,self.verdict,prob,self.travel,near)
        self.preconditions.append([self.step,j,self.verdict,prob,self.travel,bool(near),bool(passed)])
        self.counts["prechecks"] += 1
        if passed:
            return
        self.counts["denied"] += 1
        self.slot = j
        self.pose = pose.copy()
        self.clearance = self.cursor = self.waited = 0
        left = self.budget-self.step
        if j not in self.replayed and left>=self.durations[j]+.65*sum(self.durations[j+1:]):
            self.replayed.add(j)
            self.counts["stage_retry40"] += 1
            if self.specialized:
                self.restart(p)
            else:
                self.attempts += 1
                self.enter("retry")
            if op in ("in","on"):
                self.search = (j,pose["center"],0,None)
        else:
            self.blocked40 = True
            self.checkpoint_slot = -1
            self.enter("done")

    def refine_axis(self,p,a,j,phase,load):
        if phase not in ("pull","push","swing","rotate"):
            self.anchor40 = None
            self.axis_fit = Axis()
            return
        pose = self.initial[j]
        rotary = phase in ("rotate","swing")
        if not rotary and not pose["drawer"]:
            return
        prior = np.array([0.,0.,1.]) if rotary else pose["rot"][:,0]
        if self.anchor40 is None:
            self.anchor40 = p[:3].copy()
        shift = p[:3]-self.anchor40
        if load<.5 and self.grip<.25 and not (phase=="pull" and abs(p[7]-p[8])>.009):
            return
        self.travel = max(self.travel,float(np.linalg.norm(shift) if rotary else shift@prior))
        if self.variant=="no_axis":
            return
        estimated = self.axis_fit.update(p[:3],prior,rotary)
        if estimated is None:
            return
        self.counts["axis_fit"] += 1
        if rotary:
            projected = hinge_step(a[:3],p[:3],pose["center"],pose["dest"],estimated,self.anchor40)
        else:
            direction = estimated if self.ops[j]=="open" else -estimated
            projected = clamp_axis(a[:3],direction,self.anchor40-p[:3],.09)
        a[:3] = .6*a[:3]+.4*projected

    def locate(self,frames,j,guess):
        point = super().locate(frames,j,guess)
        # A fallen object can remain near pickup instead of following the hand.
        if (point is None and self.variant!="no_recovery" and self.search is not None
                and self.search[2]>=5 and self.loss_guess is not None):
            point = super().locate(frames,j,self.loss_guess)
            self.counts["fallback40"] += 1
        return point

    @torch.no_grad()
    def control(self,p,images,dual):
        j,phase = self.slot,self.phase
        if self.blocked40:
            self.step += 1
            return np.array([0.,0.,0.,0.,0.,0.,-1.])
        a = super().control(p,images,dual).copy()
        x = self.x40
        current = self.phase
        # Avoid sweeping a rotary tool through free space after a missed approach.
        if (self.specialized and self.ops[j]=="turnon" and current=="descend"
                and self.slot==j and self.cursor<len(self.skills[j]["phase"])
                and self.skills[j]["phase"][self.cursor]=="rotate" and self.align_steps<18):
            entry = self.reference(self.skills[j],self.cursor)
            error = entry-p[:3]
            if np.linalg.norm(error[:2])>.025:
                self.cursor -= 1
                self.align_steps += 1
                self.counts["align40"] += 1
                a[:3] = np.clip(12*error,-.5,.5)
                a[2] = max(.12,a[2]) if p[2]<entry[2]+.018 else 0.
        if (self.specialized and self.ops[j]=="open" and current in ("descend","close")
                and self.slot==j):
            # The high handle needs a lower approach than the demonstration reference.
            target = self.initial[j]["center"][2]+.006
            a[2] = np.clip(16*(target-p[2]),-.45,.45)
        if self.variant!="no_rl" and j==self.slot and current in ("pull","push","rotate","swing","insert","place"):
            q = self.model40.values(x)
            best = int(q.argmax())
            if best and q[best]-q[0]>.012:
                a[:3] = np.clip(a[:3]*GAINS[best],-1.,1.)
                self.counts["rl_changes"] += 1
        force,touch,support,prob = self.model40.predict(x,a)
        if self.variant=="no_force":
            force = 0.
        if self.slot>j and self.variant!="no_verify" and prerequisite(self.ops[j],self.ops[self.slot]):
            self.gate(j,p,prob)
            if self.slot==j:
                a = np.array([0.,0.,.16,0.,0.,0.,-1.])
        if self.phase=="retry" and phase!="retry" and self.slot==j:
            self.align_steps = 0
            self.loss_guess = self.initial[j]["center"].copy()
        elif self.slot!=j:
            self.loss_guess = None
        if j!=self.slot or self.phase in ("retry","done"):
            self.travel = 0.
            self.anchor40 = self.held_width = None
            self.axis_fit = Axis()
            self.open_ticks = self.delay40 = 0
            return a
        self.refine_axis(p,a,j,current,force)
        limit = 55. if current=="place" else 32.
        if current in ("pull","push","rotate","swing","insert","place") and force>limit:
            a[:3] *= np.clip(limit/force,.78,1.)
            self.counts["force_limit"] += 1
        if current=="carry" and self.variant!="no_recovery":
            width = abs(float(p[7]-p[8]))
            if self.held_width is None:
                self.held_width = width
            opening = width-self.held_width
            if opening>.009 and touch<.65:
                a[:3] *= .25
                a[-1] = 1.
                self.counts["brake40"] += 1
                self.open_ticks += 1
            else:
                self.open_ticks = 0
            if self.open_ticks>=2 and not self.attempts and self.allowed(90):
                if self.specialized:
                    self.restart(p)
                else:
                    self.attempts += 1
                    self.retries += 1
                    self.enter("retry")
                self.loss_guess = self.initial[j]["center"].copy()
                self.search = (j,p[:3]-self.offset,0,None)
                self.counts["recover40"] += 1
                a = np.array([0.,0.,.15,0.,0.,0.,-1.])
        else:
            self.held_width = None
            self.open_ticks = 0
        if self.variant!="no_release" and self.ops[j] in ("in","on"):
            if current=="place" and a[2]<-.12 and abs(float(x[5]))<.10:
                a[:3] *= .84
                self.counts["settle40"] += 1
            if (current=="release" and a[-1]<0 and self.delay40<2 and touch>.35
                    and support<.55 and self.slot_budget>12):
                a[:3] = [0.,0.,-.045 if force<15. else 0.]
                a[3:6] = 0.
                a[-1] = 1.
                self.delay40 += 1
                self.counts["settle40"] += 1
            if current=="retract" and self.age<4:
                a[:2] *= .3
                a[2] = min(a[2],.28)
        return np.clip(a,-1.,1.)
