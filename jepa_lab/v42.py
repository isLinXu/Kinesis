"""Volume-aware feedback with bilateral sensing and conservative skill selection."""
import numpy as np
import torch
from .contact_v40 import GAINS,Axis
from .contact_v41 import family
from .v39 import Adaptive
from .v40 import prerequisite,ContactServo


from .v41 import ReviewServo,decision
from .volume_v42 import Cavity,burner
from .contact_v42 import select,predict


class PhysicalServo(ReviewServo):
    def __init__(self,*args,skills,**kwargs):
        super().__init__(*args,**kwargs)
        self.skills42 = skills
        self.hot = 0.
        self.release_estimate = None
        self.evidence = []
        self.dwell = 0
        self.strong = False
        self.counts.update(assess=0,volume=0,correction=0,tip_adjust=0,rl_proposed=0,
                           rl_rejected=0,rl_applied=0,settle42=0,recover42=0,brake42=0)

    def stove(self,frames,j):
        pivot = self.initial[j]["dest"]
        center = self.initial[j+1]["dest"] if j+1<len(self.initial) else pivot+[.15,0,.02]
        return burner(frames,self.cams,center)

    def start_views(self,images):
        super().start_views(images)
        if self.ops[0]=="turnon":
            self.hot = self.stove(images,0)

    def cavity(self,j):
        pose = self.initial[j]
        return Cavity(pose["center"],pose["dest"],"microwave" in self.language)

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
        clearance = None
        signal = None
        if self.variant!="no_verify":
            self.counts["assess"] += 1
            if name=="knob":
                signal = self.stove(frames,j)
                passed = (signal>.045 or self.hot>.065 or score>=cutoff or
                          (passed and self.travel>.014 and self.travel<.075))
            if name in ("drawer_in","cavity") and self.variant!="no_volume":
                box = self.cavity(j)
                clearance = box.clearance(track.pos).tolist()
                if self.release_estimate is not None and self.release_estimate[0]==j:
                    # A lifted tracker after opening can follow the hand out of the drawer.
                    alternate = box.clearance(self.release_estimate[1])
                    if name=="drawer_in" and min(clearance[:2])>-.02:
                        clearance[2] = max(clearance[2],float(alternate[2]))
                self.counts["volume"] += 1
                if name=="cavity":
                    passed = min(clearance)>-.015 and (passed or score>.20)
                else:
                    passed = passed and min(clearance)>-.055
        self.evidence.append([name,clearance,self.hot,signal])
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
        action = Adaptive.control(self,p,images,dual).copy()
        x = self.input41
        phase = self.phase
        if j!=self.slot or phase in ("done","retry"):
            if self.slot>j and prerequisite(self.ops[j],self.ops[self.slot]):
                _,_,prob = self.net41.predict(x,action)
                self.check41(j,p,images,prob)
                if self.slot==j:
                    action = np.array([0.,0.,.14,0.,0.,0.,-1.])
            self.strong = False
            self.dwell = 0
            self.release_estimate = None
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
            values = torch.stack([m.values(x) for m in self.skills42])
            proposed,k = select(values,self.variant=="ungated")
            self.counts["rl_proposed"] += int(proposed!=0)
            self.counts["rl_rejected"] += int(proposed!=0 and not k)
            if k:
                action[:3] *= 1.+.35*(GAINS[k]-1.)
                self.counts["rl_applied"] += 1
        wrench,_,_ = self.net41.predict(x,np.clip(action,-1,1))
        ContactServo.refine_axis(self,p,action,j,phase,np.linalg.norm(wrench[:3]))
        left,right,sl,sr,persist = predict(self.skills42,x,np.clip(action,-1,1)).tolist()
        sensing = self.variant!="no_tips"
        if phase=="release" and prior!="release" and self.ops[j]=="in":
            self.release_estimate = (j,p[:3]-self.offset)
        if (self.variant!="no_volume" and self.ops[j]=="in"
                and ("microwave" in self.language or "drawer" in self.language)
                and phase in ("insert","push","place")):
            box = self.cavity(j)
            point = p[:3]-self.offset
            if phase=="push":
                point = self.tracks[j].pos
            if box.local(point)[1]<-.055:
                action[:3] += box.correction(point)*(.4 if phase=="place" else 1.)
                self.counts["correction"] += 1
        if phase in ("lift","carry") and sensing:
            if min(left,right)>1.:
                self.strong = True
            if max(sl,sr)>.35 and min(left,right)<2. and max(left,right)>3.:
                action[:3] *= .75
                action[-1] = 1.
                self.counts["tip_adjust"] += 1
        if (self.variant!="no_release" and phase=="release" and action[-1]<0
                and self.ops[j] in ("on","in") and self.dwell<3 and self.slot_budget>10
                and persist<.3 and self.support<.45 and self.grip>.4
                and (not sensing or min(left,right)>.4)):
            action[:6] = 0.
            action[2] = -.035
            action[-1] = 1.
            self.dwell += 1
            self.counts["settle42"] += 1
        if phase=="carry" and self.variant!="no_recovery":
            width = abs(float(p[7]-p[8]))
            if self.width41 is None:
                self.width41 = width
            lost = self.strong and max(left,right)<.3 and self.grip<.25
            if width-self.width41>.013 or lost:
                self.loss41 += 1
                action[:3] *= .35
                action[-1] = 1.
                self.counts["brake42"] += 1
            else:
                self.loss41 = 0
            if self.loss41>=3 and not self.attempts and self.allowed(95):
                if self.specialized:
                    self.restart(p)
                else:
                    self.retries += 1
                    self.attempts += 1
                    self.enter("retry")
                self.search = (j,p[:3]-self.offset,0,None)
                self.counts["recover42"] += 1
                action = np.array([0.,0.,.15,0.,0.,0.,-1.])
        else:
            self.width41 = None
            self.loss41 = 0
        return np.clip(action,-1.,1.)
