"""Fused grasp evidence, recovery value and precision placement."""
import numpy as np
import torch
from .evidence_v45 import Evidence,assess
from .collision_v45 import plan
from .v44 import Lifecycle
from .v41 import ReviewServo


def authorize(p,value,opening,arm):
    # Confirmed wide opening gets a smaller intervention cost.
    evidence = p<.32 if arm!="no_fusion" else True
    margin = -.08 if opening>.018 else .015
    return bool(evidence and (arm.endswith("no_benefit") or value>margin))


def fine_action(a,language,phase,age,velocity):
    out = a.copy()
    if "wine bottle" in language:
        if phase=="place":
            out[:2] -= np.clip(velocity[:2]*19,-.17,.17)
            out[2] = max(out[2],-.105)
            out[3:6] *= .45
            if "rack" in language:
                out[2] = max(out[2],-.045)
                out[1] -= .08
        if phase=="release":
            out[:6] *= .12
    elif "book" in language:
        if phase=="place" and age>29:
            out[:2] *= .65
            out[2] = np.clip(out[2],-.13,.17)
        elif phase=="release":
            out[:3] *= .18
            out[3:6] *= .2
        if phase=="place" and age>=24:
            out[:2] += [.04,-.035]
    return np.clip(out,-1.,1.)


class Precision(Evidence):
    def __init__(self,*args,model45,arm45,**kw):
        super().__init__(*args,**kw)
        self.model45 = model45
        self.arm45 = arm45
        self.baseline = arm45.endswith("no_recovery")
        if self.baseline:
            self.variant = "full"
        if arm45=="no_release":
            self.use_skills = False
        self.mode = "no_insert"  # replace v4.4 alignment with swept collision tests
        self.decisions45 = []
        self.plans45 = []
        self.prob45 = None
        self.counts.update(grant45=0,deny45=0,book45=0,bottle45=0,plan45=0,blocked45=0)

    def check41(self,j,p,frames,prob):
        if self.arm45=="no_physical":
            return ReviewServo.check41(self,j,p,frames,prob)
        return super().check41(j,p,frames,prob)

    def retry(self):
        if self.baseline:
            return Lifecycle.retry(self)
        return super().retry()

    def infer(self,p):
        return ReviewServo.infer(self,p) if self.baseline else super().infer(p)

    @torch.no_grad()
    def control(self,p,images,dual):
        phase,j,age = self.phase,self.slot,self.age
        velocity = p[:3]-self.hist[-1][:3] if self.hist else np.zeros(3)
        a = super().control(p,images,dual)
        self.prob45 = None
        if self.sample45 is not None:
            prob,value = assess(self.model45,self.sample45)
            self.prob45 = prob
            if not self.baseline and self.candidate and self.streak==2:
                grant = authorize(prob,value,self.sample45[13],self.arm45)
                self.decisions45.append([self.step+9,j,phase,prob,value,float(self.sample45[13]),grant])
                if grant:
                    self.counts["grant45"] += 1
                    self.choice44 = None
                    return self.recover43(p)
                self.counts["deny45"] += 1
        if self.slot!=j or self.phase in ("done","retry"):
            return a
        if "microwave" in self.language and self.ops[j]=="in" and phase in ("insert","push") and self.arm45!="no_insert":
            point = p[:3]-self.offset if phase=="insert" else self.tracks[j].pos
            load = np.linalg.norm(self.net41.predict(self.input41,a)[0][:3])
            a,detail = plan(point,self.initial[j]["dest"],self.tracks[j+1].pos,
                            self.tracks[j].rot,a,load)
            self.plans45.append([self.step+9,phase,*detail])
            self.counts["plan45"] += 1
            self.counts["blocked45"] += int(detail[2])
        if phase in ("place","release") and self.arm45 not in ("no_fine","no_release"):
            for key,noun in (("bottle","wine bottle"),("book","book")):
                if noun in self.language and self.arm45!="no_"+key:
                    a = fine_action(a,self.language,phase,age,velocity)
                    self.counts[key+"45"] += 1
        return a
