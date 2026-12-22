"""Lifecycle-aware servo with independent acquisition retry and loss recovery."""
import numpy as np
import torch
from .v43 import Causal
from .v41 import ReviewServo
from .recovery_v43 import refine
from .value_v43 import estimate
from .lifecycle_v44 import Grasp,gain,approve


def release(language,op,score):
    if any(k in language for k in ("book","drawer","basket","caddy")):
        return False
    if "moka" in language and "stove" in language:
        return True
    return score>(.004 if op=="in" else 0.)


def approach(box,point,action,load):
    # Evaluate swept clearance in the estimated cavity frame. A front
    # margin keeps the object beyond the door sweep before withdrawal.
    local = box.local(point)
    margin = box.clearance(point)
    v = box.axes@action[:3]
    tight = min(margin[0],margin[2])<.014
    v[[0,2]] += np.clip(-2.5*local[[0,2]],-.14,.14)
    if tight or load>22:
        v[1] = min(v[1],0.)
    elif local[1]<-.035:
        v[1] += min(.13,-local[1])
    elif local[1]>.055:
        v[1] = min(0.,v[1])
    a = action.copy()
    a[:3] = box.axes.T@v
    return np.clip(a,-1.,1.),tight


class Lifecycle(Causal):
    def __init__(self,*args,mode,table=None,experiment=None,**kw):
        super().__init__(*args,arm43="physical_only",**kw)
        self.mode = mode
        self.table = table
        self.experiment = experiment
        self.monitor = mode not in ("physical_only","physical_skills","friction_no_recovery")
        self.use_skills = mode not in ("physical_only","physical_recovery")
        if self.monitor:
            self.variant = "no_recovery"
        self.grasp = Grasp()
        self.states44 = []
        self.events44 = []
        self.choice44 = None
        self.counts.update(acquire44=0,held44=0,sliding44=0,lost44=0,brake44=0,
                           grant44=0,deny44=0,release44=0,insert44=0,align44=0)

    def check41(self,j,p,frames,prob):
        if self.mode=="no_physical":
            return ReviewServo.check41(self,j,p,frames,prob)
        return super().check41(j,p,frames,prob)

    def retry(self):
        if self.monitor and self.phase=="carry" and self.grasp.anchor is not None:
            return False
        # Keep v4.1 acquisition retries, including empty-finger lift retries.
        lifting = self.phase=="lift"
        ok = ReviewServo.retry(self)
        if lifting and ok:
            self.counts["acquire44"] += 1
        return ok

    def infer(self,p):
        x = ReviewServo.infer(self,p)
        if self.monitor and self.phase=="carry" and self.grasp.anchor is not None:
            self.loss_ticks = 0
        return x

    @torch.no_grad()
    def control(self,p,images,dual):
        j,phase,age = self.slot,self.phase,self.age
        transport = phase in ("lift","carry") and self.ops[j] in ("on","in")
        enabled = self.monitor and transport and (phase!="lift" or self.mode!="no_lift")
        if enabled:
            previous = self.grasp.state
            features = self.grasp.observe(self.observe43(p),phase=="lift",self.mode!="no_progressive")
            state = self.grasp.state
            if previous!=state:
                self.states44.append([self.step+10,j,phase,state])
            if state in ("held","sliding","lost"):
                self.counts[state+"44"] += 1
        else:
            self.grasp = Grasp()
        a = super().control(p,images,dual)
        if j!=self.slot or self.phase in ("done","retry"):
            self.choice44 = None
            return a
        if enabled and self.phase in ("lift","carry"):
            if state=="sliding":
                a[:3] *= .7
                a[-1] = 1.
                self.counts["brake44"] += 1
            if state=="lost" and self.grasp.bad==2 and not self.attempts and self.allowed(80):
                if self.experiment:
                    v,s,m = 0.,0.,0.
                    grant = self.experiment=="recover" and not self.events44
                else:
                    v,s,m = gain(self.table,features)
                    grant = self.mode=="slip_no_benefit" or self.mode=="no_benefit" or approve(v,s,m)
                self.events44.append([self.step+9,j,phase,features.tolist(),v,s,m,bool(grant)])
                if grant:
                    self.counts["grant44"] += 1
                    self.choice44 = None
                    return self.recover43(p)
                self.counts["deny44"] += 1
        if not self.use_skills or self.ops[j] not in ("in","on"):
            return a
        if "microwave" in self.language:
            if self.mode!="no_insert" and phase in ("insert","push"):
                point = p[:3]-self.offset if phase=="insert" else self.tracks[j].pos
                force = self.net41.predict(self.input41,a)[0]
                a,tight = approach(self.cavity(j),point,a,np.linalg.norm(force[:3]))
                self.counts["insert44"] += 1
                self.counts["align44"] += int(tight)
        elif self.mode!="no_release" and phase in ("place","release","retract"):
            if self.choice44 is None:
                v,s = estimate(self.values43["skill"],self.latest43)
                score = v-.25*s
                self.choice44 = score>0 if self.mode=="legacy_release" else release(self.language,self.ops[j],score)
            if self.choice44:
                self.counts["release44"] += 1
                a = refine(a,phase,age,p,self.initial[j],self.offset)
        return a
