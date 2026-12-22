"""Persistent loss review, support-aware release and global cavity waypoints."""
import numpy as np
import torch
from .v44 import Lifecycle
from .v41 import ReviewServo
from .evidence_v45 import Evidence,assess
from .review_v46 import Review,predict,decision
from .route_v46 import Roadmap


class Support:
    def __init__(self):
        self.settled = self.wait = 0

    def step(self,a,phase,velocity,clearance,support,load,book):
        # Require a slow vertical approach near the estimated bearing surface.
        near = clearance<(.052 if book else .075)
        contact = near and (support>.52 or load>9.) and abs(velocity[2])<.004
        self.settled = self.settled+1 if contact else 0
        out = a.copy()
        if phase=="place" and near:
            out[:2] -= np.clip(velocity[:2]*10,-.065,.065)
            out[2] = max(out[2],-.14 if book else -.1)
            if self.settled>=2:
                out[:3] *= .42
        if phase=="release" and out[-1]<0:
            if near and self.settled<2 and self.wait<3 and load<20.:
                self.wait += 1
                out[:6] = 0.
                out[2],out[-1] = -.035,1.
            else:
                out[:6] *= .25
        return np.clip(out,-1.,1.)


class Persistent(Evidence):
    def __init__(self,*args,model45,model46,arm46,**kw):
        super().__init__(*args,**kw)
        self.arm46 = arm46
        self.model45,self.model46 = model45,model46
        self.old = arm46.endswith("no_recovery")
        if self.old:
            self.variant = "full"
        if arm46!="no_insert":
            self.mode = "no_insert"
        self.review = Review()
        self.pad = Support()
        self.prob45 = None
        self.log46,self.routes46,self.support46 = [],[],[]
        self.path = []
        self.last_plan = -100
        self.last_stage = None
        self.counts.update(grant46=0,override46=0,deny46=0,book46=0,bottle46=0,
                           plan46=0,found46=0,follow46=0,wait46=0)

    def check41(self,j,p,frames,prob):
        if self.arm46=="no_physical":
            return ReviewServo.check41(self,j,p,frames,prob)
        return super().check41(j,p,frames,prob)

    def retry(self):
        return Lifecycle.retry(self) if self.old else super().retry()

    def infer(self,p):
        return ReviewServo.infer(self,p) if self.old else super().infer(p)

    def guide(self,a,p,j,phase):
        pushing = phase=="push"
        target = self.initial[j]["dest"]
        point = (self.tracks[j].pos if pushing else p[:3]-self.offset)-target
        graph = Roadmap(self.tracks[j].rot,self.tracks[j+1].pos-target,pushing)
        if self.step-self.last_plan>=8 or self.last_stage!=phase:
            self.last_stage,self.last_plan = phase,self.step
            self.path = graph.route(point)
            self.counts["plan46"] += 1
            self.counts["found46"] += int(bool(self.path))
            self.routes46.append([self.step+9,phase,graph.angle,point.tolist(),[v.tolist() for v in self.path]])
        while self.path and np.linalg.norm(self.path[0]-point)<.014:
            self.path.pop(0)
        if self.path and not graph.collisions(point[None],self.path[0][None])[0]:
            desired = np.clip(13*(self.path[0]-point),-.55,.55)
            a[:3] = desired
            self.counts["follow46"] += 1
        elif phase in ("push","insert"):
            # No safe graph edge. Retreat towards the entrance if feasible.
            back = point+np.array([0.,-.01,0.])
            a[:3] = 0.
            if not graph.collisions(point[None],back[None])[0]:
                a[1] = -.10
        return a

    @torch.no_grad()
    def control(self,p,images,dual):
        j,phase = self.slot,self.phase
        velocity = p[:3]-self.hist[-1][:3] if self.hist else np.zeros(3)
        a = super().control(p,images,dual).copy()
        self.prob45 = None
        if self.sample45 is None:
            self.review = Review()
        else:
            self.prob45,_ = assess(self.model45,self.sample45)
            stage,x = self.review.observe(self.sample45,self.prob45)
            steps = self.review.suspect
            if not self.old and self.candidate and steps in (2,3,5,8,12):
                value,risk = predict(self.model46,x)
                if self.arm46=="no_review":
                    stage = "uncertain"
                    if steps!=2:
                        return a
                choice = decision(stage,self.prob45,value,risk,self.arm46)
                self.log46.append([self.step+9,j,phase,stage,steps,self.prob45,value,risk,choice])
                if choice in ("recover","override"):
                    self.counts["grant46"] += 1
                    self.counts["override46"] += int(choice=="override")
                    self.choice44 = None
                    return self.recover43(p)
                self.counts["deny46"] += 1
        if j!=self.slot or self.phase in ("retry","done"):
            self.pad = Support()
            self.last_stage = None
            return a
        if (self.arm46!="no_insert" and "microwave" in self.language and self.ops[j]=="in"
                and phase in ("carry","insert","push") and self.phase in ("carry","insert","push")):
            return self.guide(a,p,j,phase)
        if phase not in ("place","release"):
            self.pad = Support()
        elif self.arm46!="no_support":
            for noun,key in (("wine bottle","bottle"),("book","book")):
                if noun not in self.language or self.arm46=="no_"+key:
                    continue
                z = p[2]-self.offset[2]-self.initial[j]["dest"][2]
                load = float(np.linalg.norm(self.net41.predict(self.input41,a)[0][:3]))
                before = self.pad.wait
                a = self.pad.step(a,phase,velocity,z,self.support,load,key=="book")
                self.counts["wait46"] += self.pad.wait-before
                self.counts[key+"46"] += 1
                self.support46.append([self.step+9,phase,float(z),self.support,load,self.pad.settled,self.pad.wait])
        return a
