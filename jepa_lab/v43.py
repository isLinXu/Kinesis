"""Separate slip warning, pre-action loss evidence and intervention advantage."""
import numpy as np
import torch
from .v41 import ReviewServo
from .v42 import PhysicalServo
from .recovery_v43 import Protected,refine
from .value_v43 import estimate


class Observer:
    def __init__(self):
        self.streak = 0
        self.loaded = False
        self.reference = None

    def update(self,x,risk):
        width,opening,grip,_,gap = x[:5]
        if self.reference is None:
            self.reference = gap
        if grip>.45 or .006<width<.055:
            self.loaded = True
        separation = gap-self.reference>.028
        empty = width<.004 and grip<.15
        opened = opening>.016
        evidence = self.loaded and ((opened and (separation or grip<.5 or opening>.026))
                                    or (empty and separation))
        self.streak = self.streak+1 if evidence else 0
        warning = self.loaded and (evidence or opening>.009 or risk>.22)
        return bool(warning),self.streak>=2


def authorize(warn,confirmed,advantage,uncertainty,mode):
    if not warn or (mode!="no_confirmation" and not confirmed):
        return False
    return mode!="no_benefit" and advantage-.5*uncertainty>.008 or mode=="no_benefit"


class Causal(Protected):
    stove = PhysicalServo.stove
    cavity = PhysicalServo.cavity

    def __init__(self,*args,values,arm43,**kwargs):
        super().__init__(*args,**kwargs)
        self.arm43 = arm43.removeprefix("slip_").removeprefix("friction_")
        self.active43 = self.arm43 not in ("physical_only","physical_skills","no_recovery")
        self.skills43 = self.arm43 not in ("physical_only","physical_recovery")
        if not self.active43:
            self.variant = "full"
        self.hot = 0.
        self.evidence = []
        self.release_estimate = None
        self.values43 = values
        self.observer = Observer()
        self.actions43 = []
        self.skill_choice = None
        self.warn_ticks = 0
        self.counts.update(assess=0,volume=0,warn43=0,confirmed43=0,brake43=0,
                           restart43=0,rejected43=0,insert43=0,release43=0)

    def start_views(self,images):
        super().start_views(images)
        if self.ops[0]=="turnon":
            self.hot = self.stove(images,0)

    def check41(self,j,p,frames,prob):
        if self.arm43=="no_physical":
            return ReviewServo.check41(self,j,p,frames,prob)
        return PhysicalServo.check41(self,j,p,frames,prob)

    def retry(self):
        if not self.active43:
            return ReviewServo.retry(self)
        return super().retry()

    def infer(self,p):
        if not self.active43:
            return ReviewServo.infer(self,p)
        return super().infer(p)

    @torch.no_grad()
    def control(self,p,images,dual):
        j,phase,age = self.slot,self.phase,self.age
        x = self.observe43(p)
        self.latest43 = x
        warn = confirmed = False
        risk = 0.
        if phase=="carry" and self.active43:
            risk = estimate(self.values43["slip"],x,24)[0]
            warn,confirmed = self.observer.update(x,risk)
        else:
            self.observer = Observer()
            self.warn_ticks = 0
        action = super().control(p,images,dual).copy()
        if self.slot!=j or self.phase in ("retry","done"):
            self.release_estimate = self.skill_choice = None
            return action
        if self.phase=="release" and phase!="release" and self.ops[j]=="in":
            self.release_estimate = (j,p[:3]-self.offset)
        if warn and self.phase=="carry":
            self.counts["warn43"] += 1
            self.counts["confirmed43"] += int(confirmed)
            self.warn_ticks += 1
            value,sigma = estimate(self.values43["recover"],x)
            grant = (not self.attempts and self.allowed(80) and
                     authorize(warn,confirmed,value,sigma,self.arm43))
            self.actions43.append([self.step,j,"recover",risk,confirmed,value,sigma,bool(grant)])
            if grant:
                self.counts["restart43"] += 1
                return self.recover43(p)
            self.counts["rejected43"] += 1
            if self.warn_ticks<=2 and (confirmed or risk>.22):
                action[:3] *= .6
                self.counts["brake43"] += 1
            action[-1] = 1.
        microwave = "microwave" in self.language
        skill = phase in ("insert","push") if microwave else phase in ("place","release","retract")
        if skill and self.skills43 and self.ops[j] in ("in","on"):
            name = "insert" if microwave else "skill"
            if self.skill_choice is None:
                value,sigma = estimate(self.values43[name],x)
                self.skill_choice = (value-.25*sigma>0. and self.arm43!=("no_insert" if microwave else "no_release"))
                self.actions43.append([self.step,j,name,0.,False,value,sigma,bool(self.skill_choice)])
            if self.skill_choice:
                self.counts["insert43" if microwave else "release43"] += 1
                action = refine(action,phase,age,p,self.initial[j],self.offset)
        return action
