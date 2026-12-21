"""Closed-loop skill references with learned dynamics, budget and loss verification."""
from types import SimpleNamespace
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .models_v38 import World,state,FAILURES
from .protocol_v38 import WEIGHTS
from .regrasp_v37 import SearchServo, choose, noun, candidates
from .v34 import unpack
from .features_v37 import features
from .v37 import filtered


def load38():
    blob = torch.load(WEIGHTS,map_location="cpu",weights_only=True)
    net = World()
    net.load_state_dict(blob["net"])
    return SimpleNamespace(net=net.eval(),skills=unpack(blob["skills"]))


def allocation(remaining,durations,risk,speed):
    """Protect later operations and assign slack in proportion to predicted risk."""
    nominal = np.maximum(1.,np.asarray(durations,float))
    adjusted = nominal.copy()
    adjusted[0] *= np.clip(speed,.8,1.35)*(1+.45*risk)
    fraction = adjusted[0]/adjusted.sum()
    return max(0,min(int(remaining),int(round(remaining*fraction))))


def loss_evidence(width,reference,grip,disagreement,miss):
    # Absolute jaw width alone cannot distinguish a wide payload from a slip.
    opening = width-reference
    if opening>.013 and (grip<.65 or disagreement>.028 or opening>.021):
        return True
    return width<.004 and grip<.18 and (disagreement>.035 or miss>.8)


def plan(net,x,sequence,target,pressure,verify=True):
    """Enumerate nominal, settle and catch-up options over a short learned horizon."""
    gains = torch.tensor([1.,.68,1.17])
    sim = x.repeat(3,1)
    cost = torch.tensor([0.,.004,.006])
    for k,nominal in enumerate(sequence):
        act = torch.as_tensor(nominal,dtype=torch.float32).repeat(3,1)
        act[:,:3] *= gains[:,None]
        sim = net.rollout(sim,act.clamp(-1,1))
        err = (sim[:,:3]-torch.as_tensor(target[k],dtype=torch.float32)).norm(dim=-1)
        cost += err*(1+pressure)
        if verify:
            z = net.encode(sim)
            bad = net.classifier(z).softmax(-1)[:,1:5].sum(-1)
            cost += .01*(bad-net.verify(z).sigmoid().flatten())
    best = int(cost.argmin())
    return float(gains[best]),float(cost[best])


class Hierarchy(SearchServo):
    def __init__(self,bank,language,arm,visual,detector,predictor,model,budget,learned):
        super().__init__(bank,language,arm,visual,detector,predictor,model,budget)
        self.world = learned.net
        self.skills = learned.skills.get(language,[])
        # Always retain the general controller for absent or incompatible demonstrations.
        self.specialized = (arm!="no_skill" and len(self.skills)==len(self.ops)
                            and all(v and v["op"]==op for v,op in zip(self.skills,self.ops))
                            and (len(self.ops)>1 or self.ops[0] in ("open","turnon","close")
                                 or "book" in language))
        self.guard = arm not in ("no_guard","slip_no_guard")
        self.counts.update(veto=0,skill_steps=0,mpc_calls=0,mpc_change=0,
                           macro_calls=0,macro_wait=0,budget_checks=0,restarts=0,verified=0,failed_checks=0)
        self.durations = ([len(v["phase"]) for v in self.skills] if self.specialized else
                          [82 if op in ("turnon","open","close","push") else 110 for op in self.ops])
        self.cursor = self.loss_ticks = self.stage_start = self.pause = 0
        self.reference_width = None
        self.speed_ratio = 1.
        self.risk = .5
        self.verdict = 0.
        self.failure = 0
        self.slot_budget = budget
        self.log = []
        self.offset = np.zeros(3)
        self.restart_target = None
        self.clearance = 0
        self.waited = 0

    def need_gate(self):
        return not self.specialized and super().need_gate()

    def allowed(self,cost=95):
        if self.arm=="no_budget":
            return super().allowed(cost)
        return self.slot_budget>=cost

    def retry(self):
        if self.guard and self.phase=="carry" and self.loss_ticks<2:
            self.counts["veto"] += 1
            return False
        return super().retry()

    def reference(self,skill,t):
        s = self.initial[self.slot]
        return skill["ref"][t]+s["center"]+skill["weight"][t]*(s["dest"]-s["center"])

    def infer(self,p):
        tr = self.tracks[self.slot]
        pose = self.initial[self.slot]
        x = state(p,self.hist[-1] if self.hist else p,pose["center"],pose["dest"],tr.pos,
                  self.phase,self.ops[self.slot])
        x = torch.as_tensor(x,dtype=torch.float32)
        z = self.world.encode(x)
        probs = self.world.classifier(z).softmax(-1)
        self.failure = int(probs.argmax())
        self.verdict = float(self.world.verify(z).sigmoid().item())
        self.risk = float(probs[1:5].sum()) if self.arm!="no_verifier" else .5
        left = self.budget-self.step
        if self.arm!="no_budget":
            self.slot_budget = allocation(left,self.durations[self.slot:],self.risk,self.speed_ratio)
            self.counts["budget_checks"] += 1
        else:
            self.slot_budget = max(0,left-sum(self.durations[self.slot+1:]))
        if self.phase=="carry":
            width = abs(float(p[7]-p[8]))
            if self.reference_width is None:
                self.reference_width = width
            gap = np.linalg.norm(p[:3]-tr.pos-self.offset)
            missed = float(probs[1]+probs[2]) if self.arm!="no_verifier" else 0.
            lost = loss_evidence(width,self.reference_width,getattr(self,"grip",0.),gap,missed)
            self.loss_ticks = self.loss_ticks+1 if lost else 0
        else:
            self.reference_width = None
            self.loss_ticks = 0
        return x

    def macro(self,x,nominal,j):
        """Compare transition, guarded dwell and retreat for another attempt."""
        retry = (self.arm!="no_verifier" and self.verdict<.2 and self.failure in (1,2,3,4)
                 and self.attempts==0 and self.allowed(max(80,int(.85*self.durations[j]))))
        if self.arm=="no_mpc":
            return 2 if retry else 0
        self.counts["macro_calls"] += 1
        sim = x.repeat(3,1)
        actions = torch.zeros(3,7)
        actions[:,6] = -1.
        actions[0,:] = torch.as_tensor(nominal,dtype=torch.float32)
        actions[2,2] = .45
        if j+1<len(self.skills):
            vector = self.initial[j+1]["center"]-self.initial[j]["center"]-x[:3].numpy()
            actions[0,:3] = torch.tensor(np.clip(vector*2,-.5,.5))
            actions[0,2] = .4
        for _ in range(6):
            sim = self.world.rollout(sim,actions)
        cost = torch.tensor([0.,.04,.15])
        if self.arm!="no_verifier":
            z = self.world.encode(sim)
            cost += self.world.classifier(z).softmax(1)[:,1:5].sum(1)*.5
            cost -= self.world.verify(z).sigmoid().flatten()
        cost += (sim[:,9:12]-x[9:12]).norm(dim=1)
        if retry:
            cost[2] -= .3*self.risk
        else:
            cost[2] = torch.inf
        if self.waited>=4 or self.slot_budget<8:
            cost[1] = torch.inf
        return int(cost.argmin())

    def choose_gain(self,x,sequence,targets):
        if self.arm=="no_mpc":
            return 1.
        self.counts["mpc_calls"] += 1
        gain,_ = plan(self.world,x,sequence,targets,float(self.slot_budget<50),self.arm!="no_verifier")
        self.counts["mpc_change"] += int(gain!=1.)
        return gain

    def check(self,j):
        self.log.append([self.step,j,self.slot_budget,self.verdict,FAILURES[self.failure]])
        if self.arm!="no_verifier":
            self.counts["verified" if self.verdict>=.55 else "failed_checks"] += 1

    def advance(self,j):
        elapsed = self.step-self.stage_start
        self.speed_ratio = .6*self.speed_ratio+.4*elapsed/max(1,self.durations[j])
        self.stage_start = self.step
        self.cursor = self.attempts = self.waited = 0
        self.clearance = 9 if self.ops[j]=="turnon" else 0
        if j+1<len(self.initial):
            self.slot += 1
            self.counts["switches"] += 1
            self.pose = self.initial[self.slot].copy()
            self.enter("approach")
        else:
            self.enter("done")

    def restart(self,p):
        self.attempts += 1
        self.retries += 1
        self.counts["restarts"] += 1
        self.pause = 12
        self.restart_target = p[:3]-self.offset
        self.enter("retry")

    def skill_step(self,p,images,x):
        j = self.slot
        skill = self.skills[j]
        tr = self.tracks[j]
        residual,q,y,c = self.net(torch.as_tensor(features(self,p),dtype=torch.float32))
        self.grip,self.support,self.completion = q[:3].sigmoid().tolist()
        self.stability,self.gap = float(y.sigmoid().item()),float(q[3]*.08)
        self.fix = .04*c.numpy()
        self.estimate_pose = filtered(tr,residual.numpy())
        self.hist.append(p.copy())
        self.step += 1
        self.phase_counts[self.phase] += 1
        self.counts["skill_steps"] += 1
        if images is not None:
            for k,t in enumerate(self.tracks):
                t.update(images,p,k==j and self.phase in ("lift","carry","place","insert"),
                         self.step-self.last_update)
            self.last_update = self.step
        if self.clearance and self.phase!="done":
            self.clearance -= 1
            return np.array([0.,0.,.42,0.,0.,0.,-1.])
        if self.phase=="done":
            return np.array([0.,0.,0.,0.,0.,0.,-1.])
        if self.phase=="carry" and self.attempts<1:
            width = abs(float(p[7]-p[8]))
            lost = self.loss_ticks>=2 if self.guard else width>.057
            if lost and self.allowed(90):
                self.counts["active"] += 1
                self.restart(p)
        if self.pause:
            self.pause -= 1
            self.age += 1
            if not self.pause:
                if images is not None:
                    s = self.initial[j]
                    points = candidates(self.predictor.maps(images),noun(self.names[j]),self.cams,s["center"][2])
                    match = choose(points,self.restart_target,s["dest"],
                                   [o["center"] for k,o in enumerate(self.initial) if k!=j])
                    self.counts["pickup_search"] += 1
                    if match is not None:
                        dx = match-s["center"]
                        self.initial[j] = dict(s,center=match,grasp=s["grasp"]+dx)
                        self.pose = self.initial[j].copy()
                        tr.pos = match.copy()
                        self.counts["pickup_match"] += 1
                self.cursor = 0
                self.enter("approach")
            return np.array([0.,0.,.4,0.,0.,0.,-1.])
        t = self.cursor
        last = len(skill["phase"])-1
        phase = skill["phase"][t]
        if self.phase!=phase:
            self.enter(phase)
        if phase=="lift" and self.age==0:
            self.offset = np.clip(p[:3]-self.initial[j]["center"],-.09,.09)
        self.age += 1
        self.cursor += 1
        ref = self.reference(skill,t)
        nominal = skill["action"][t].copy()
        # Demonstration feedforward plus receding Cartesian and orientation feedback.
        nominal[:3] += np.clip((ref-p[:3])*12,-.4,.4)
        dr = Rotation.from_quat(skill["quat"][t])*Rotation.from_quat(p[3:7]).inv()
        nominal[3:6] += np.clip(dr.as_rotvec()*.4,-.12,.12)
        # Drawer yaw and contact geometry must follow the estimated handle.
        if self.ops[j]=="open" and self.initial[j]["drawer"]:
            axis = self.initial[j]["rot"][:,0]
            handle = self.initial[j]["center"]
            if phase=="approach":
                goal = handle+.07*axis+[0,0,.07]
            elif phase in ("close","descend"):
                goal = handle-.016*axis-[0,0,.004]
            elif phase=="pull":
                travel = np.clip((p[:3]-handle)@axis,0,.15)
                goal = handle+(.14+travel)*axis
            else:
                goal = ref
            self.planner.observe(p[:3],float(p[7]),handle,self.initial[j]["dest"])
            nominal[:6] = self.planner.plan_se3_action(p[:3],goal,nominal[-1],handle,
                self.initial[j]["dest"],gain=1.65,ee_quat_xyzw=p[3:7],
                target_yaw=np.arctan2(axis[1],axis[0])-np.pi/2)
        if phase in ("approach","carry","place","insert","rotate","push") and t%3==0:
            horizon = range(t,min(t+4,last+1))
            targets = [self.reference(skill,min(i+1,last))-self.initial[j]["center"] for i in horizon]
            nominal[:3] *= self.choose_gain(x,skill["action"][t:t+4],targets)
        if t==last:
            decision = self.macro(x,nominal,j)
            if decision==1:
                self.counts["macro_wait"] += 1
                self.waited += 1
                self.cursor = last
                return np.array([0.,0.,0.,0.,0.,0.,-1.])
            self.check(j)
            # Revisit only a confirmed missed goal, once, without starving later stages.
            if decision==2:
                self.counts["replan"] += 1
                self.restart(p)
            else:
                self.advance(j)
        elif (self.arm!="no_budget" and self.slot_budget<last-t and phase in ("approach","retract")
              and np.linalg.norm(p[:3]-ref)<.012 and skill["phase"][t+1]==phase and t+1<last):
            self.cursor += 1
            self.counts["fast"] += 1
        return np.clip(nominal,-1,1)

    @torch.no_grad()
    def control(self,p,images,dual):
        x = self.infer(p)
        if self.specialized:
            return self.skill_step(p,images,x)
        j,phase = self.slot,self.phase
        a = super().control(p,images,dual)
        if j!=self.slot or (self.phase=="done" and phase!="done"):
            self.check(j)
        if phase in ("approach","carry","place") and self.step%4==0:
            targets = [x[:3].numpy()+a[:3]*.01*k for k in (1,2,3)]
            a[:3] *= self.choose_gain(x,[a]*3,targets)
        return np.clip(a,-1,1)
