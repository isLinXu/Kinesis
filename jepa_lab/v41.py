"""Mechanism-calibrated prerequisite checks and bounded, learned skill residuals."""
import numpy as np
import torch
from .contact_v40 import GAINS,Axis
from .contact_v41 import family
from .v39 import Adaptive
from .v40 import prerequisite,ContactServo


def decision(name,score,threshold,appearance,dist,travel):
    if score>=threshold:
        return True
    if appearance is None:
        return False
    if name=="knob":
        return travel>.012 and appearance>.48
    if name=="drawer_open":
        return travel>.06 and appearance>.38
    # Occlusion is common inside the drawer. Only accept very close tracks
    # without strong appearance evidence.
    return (appearance>.52 and dist<.14) or (dist<.07 and appearance>.25)


class ReviewServo(Adaptive):
    def __init__(self,*args,committees,physics,variant):
        super().__init__(*args,committees=committees)
        self.net41,self.thresholds = physics
        self.variant = variant.removeprefix("slip_")
        self.preconditions = []
        self.reviews = []
        self.retry41 = set()
        self.frozen = False
        self.axis_fit = Axis()
        self.anchor40 = None
        self.start_contact = None
        self.travel = 0.
        self.width41 = None
        self.loss41 = 0
        self.hold41 = 0
        self.align41 = 0
        self.counts.update(axis_fit=0,prechecks=0,denied=0,review41=0,rescue41=0,rl41=0,
                           wrench41=0,settle41=0,brake41=0,regrasp41=0,repeat41=0,align41=0)

    def infer(self,p):
        x = super().infer(p)
        self.input41 = torch.cat([x,x.new_tensor(p[3:7])])
        return x

    def needs_views(self):
        if self.frozen:
            return False
        j = self.slot
        boundary = (self.specialized and j+1<len(self.ops) and self.phase!="done"
                    and self.cursor>=len(self.skills[j]["phase"])-1)
        return super().needs_views() or (self.variant!="no_review" and boundary)

    def check41(self,j,p,frames,prob):
        name = family(self.language,self.ops[j])
        cutoff = .5 if self.variant=="fixed" else self.thresholds.get(name,.35)
        score = .65*prob+.35*self.verdict
        track = self.tracks[j]
        dist = float(np.linalg.norm(track.pos[:2]-self.initial[j]["dest"][:2]))
        appearance = None
        if score<cutoff and self.variant!="no_review" and frames is not None:
            appearance = track.recheck(frames)
            self.counts["review41"] += 1
        passed = decision(name,score,cutoff,appearance,dist,self.travel)
        self.counts["rescue41"] += int(passed and score<cutoff)
        self.preconditions.append([self.step,j,self.verdict,prob,self.travel,dist<.095,bool(passed)])
        self.reviews.append([name,score,cutoff,appearance,dist])
        self.counts["prechecks"] += 1
        if passed:
            return
        self.counts["denied"] += 1
        self.slot = j
        self.pose = self.initial[j].copy()
        self.clearance = self.cursor = self.waited = 0
        if j not in self.retry41 and self.budget-self.step>=self.durations[j]+.65*sum(self.durations[j+1:]):
            self.retry41.add(j)
            self.counts["repeat41"] += 1
            if self.specialized:
                self.restart(p)
            else:
                self.attempts += 1
                self.enter("retry")
            if self.ops[j] in ("in","on"):
                self.search = (j,self.pose["center"],0,None)
        else:
            self.frozen = True
            self.enter("done")

    @torch.no_grad()
    def control(self,p,images,dual):
        if self.frozen:
            self.step += 1
            return np.array([0.,0.,0.,0.,0.,0.,-1.])
        j,prior = self.slot,self.phase
        action = super().control(p,images,dual).copy()
        x = self.input41
        phase = self.phase
        if j!=self.slot or phase in ("done","retry"):
            if self.slot>j and prerequisite(self.ops[j],self.ops[self.slot]):
                _,_,prob = self.net41.predict(x,action)
                self.check41(j,p,images,prob)
                if self.slot==j:
                    action = np.array([0.,0.,.14,0.,0.,0.,-1.])
            self.align41 = 0
            self.travel = 0.
            self.axis_fit = Axis()
            self.anchor40 = None
            self.width41 = self.start_contact = None
            self.loss41 = self.hold41 = 0
            return action
        # Match the next motion reference before entering a narrow contact region.
        if self.specialized and self.cursor<len(self.skills[j]["phase"]):
            skill = self.skills[j]
            nxt = skill["phase"][self.cursor]
            knob = self.ops[j]=="turnon" and phase=="approach" and nxt=="descend"
            cavity = "microwave" in self.language and phase=="insert" and nxt=="release"
            if (knob or cavity) and self.align41<16:
                delta = self.reference(skill,self.cursor)-p[:3]
                if np.linalg.norm(delta[:2])>.026:
                    self.cursor -= 1
                    self.align41 += 1
                    self.counts["align41"] += 1
                    action[:3] = np.clip(14*delta,-.55,.55)
                    if knob:
                        action[2] = max(0.,action[2])
            if self.ops[j]=="open" and phase in ("close","descend"):
                action[2] = np.clip(14*(self.initial[j]["center"][2]+.006-p[2]),-.4,.4)
        mechanism = phase in ("pull","push","swing","rotate","insert")
        if mechanism:
            if self.start_contact is None or prior!=phase:
                self.start_contact = p[:3].copy()
            self.travel = max(self.travel,float(np.linalg.norm(p[:3]-self.start_contact)))
        recovering = self.attempts>0 and phase in ("descend","lift","carry")
        if self.variant!="no_rl" and (mechanism or recovering or phase=="place"):
            q = self.net41.values(x)
            k = int(q.argmax())
            if k and q[k]-q[0]>.025:
                action[:3] *= 1.+.35*(GAINS[k]-1.)
                self.counts["rl41"] += 1
        wrench,persist,_ = self.net41.predict(x,np.clip(action,-1,1))
        ContactServo.refine_axis(self,p,action,j,phase,0. if self.variant=="no_wrench" else np.linalg.norm(wrench[:3]))
        if self.variant!="no_wrench" and (mechanism or phase=="place"):
            load = max(np.linalg.norm(wrench[:3])/32,np.linalg.norm(wrench[3:])/1.4)
            if load>1.:
                action[:3] *= max(.84,1./load)
                self.counts["wrench41"] += 1
        if self.variant!="no_release" and phase=="release" and action[-1]<0 and self.ops[j] in ("on","in"):
            if persist<.35 and self.support<.55 and self.grip>.35 and self.hold41<2 and self.slot_budget>10:
                action[:6] = 0.
                action[2] = -.04
                action[-1] = 1.
                self.hold41 += 1
                self.counts["settle41"] += 1
        if phase=="carry" and self.variant!="no_recovery":
            width = abs(float(p[7]-p[8]))
            if self.width41 is None:
                self.width41 = width
            if width-self.width41>.009:
                action[:3] *= .25
                action[-1] = 1.
                self.loss41 += 1
                self.counts["brake41"] += 1
            else:
                self.loss41 = 0
            if self.loss41>=2 and not self.attempts and self.allowed(90):
                if self.specialized:
                    self.restart(p)
                else:
                    self.retries += 1
                    self.attempts += 1
                    self.enter("retry")
                self.search = (j,p[:3]-self.offset,0,None)
                self.counts["regrasp41"] += 1
                action = np.array([0.,0.,.15,0.,0.,0.,-1.])
        else:
            self.width41 = None
            self.loss41 = 0
        return np.clip(action,-1.,1.)
