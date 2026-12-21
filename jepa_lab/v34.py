"""Strict RGB and proprioceptive servo policy. No simulator handle or task index."""
from collections import Counter
import numpy as np
import torch

from benchmarks.official.jepa_mpc_policy import UniversalJEPAMPC
from .spatial_v34 import predict,register
from .v31 import features
from .v32 import dynamics_input, uncertainty
from .v33 import context, PHASES, gate


def unpack(x):
    if isinstance(x,dict):
        return {k:unpack(v) for k,v in x.items()}
    if isinstance(x,list):
        return [unpack(v) for v in x]
    return x.numpy() if torch.is_tensor(x) else x


class VisualGate:
    """Score short velocity changes using frozen visual JEPA and object dynamics."""
    def __init__(self,lab,net):
        self.vision = lab.vision
        self.language = lab.language
        self.base,self.heads,self.net = lab.base,lab.heads,net
        self.device = lab.device

    @torch.no_grad()
    def choose(self,action,target,obs,prompt,p,step,phase,drawer):
        x = torch.from_numpy(self.vision.encode_dual_single(*obs))[None].to(self.device)
        pro = torch.as_tensor(p,dtype=torch.float32,device=self.device)[None]
        text = torch.from_numpy(self.language.encode_texts([prompt])).to(self.device)
        ids = torch.tensor([4],device=self.device)
        z = self.base.encode(x,pro,ids)
        h = self.heads.context(features(z,self.base.norm_proprio(pro,ids),text,ids.new_tensor([step])))
        # Strict mode has no finger contact sensors.
        touch = h.new_zeros((1,2))
        _,logits,_,aux = self.net.infer(context(h,z,pro,touch,h.new_tensor([[float(drawer)]])))
        choices = h.new_tensor(action).view(1,1,7).repeat(3,4,1)
        choices[:,:,:3] *= h.new_tensor([1.,.72,1.12])[:,None,None]
        choices.clamp_(-1,1)
        dy,prior = dynamics_input(self.base,self.heads,h.expand(3,-1),z.expand(3,-1),choices,touch.expand(3,-1))
        pred = self.net.predict(dy,aux.expand(3,-1))
        residual = (h.new_tensor(target)-pro[0,:3])/.05
        cost = (prior[:,:3]-residual).square().sum(1)
        if phase=="pull":
            cost = cost-.4*pred[:,:,3]
        else:
            cost = cost+.1*(pred[:,:,:3]-prior[:,:3]).square().sum(2)
        idx = PHASES.index(phase)
        i,reason = gate(cost,uncertainty(pred),self.net.limits[idx],phase,
                        float(logits.softmax(1).max()),True)
        return choices[i,0].cpu().numpy(),reason


class Servo:
    def __init__(self,bank,language,arm,visual=None):
        self.scene = bank[language]
        self.language = language
        self.arm = arm
        self.visual = visual
        self.planner = UniversalJEPAMPC(action_scale=.05,cem_samples=24,cem_elites=5,cem_iters=2,horizon=4)
        self.planner.reset_episode()
        self.phase,self.age,self.step = "approach",0,0
        self.slot = self.retries = self.attempts = self.releases = 0
        self.phase_counts,self.gates = Counter(),Counter()
        self.initial = []
        self.last = None
        self.stable = 0
        self.mode = "coarse" if arm=="coarse" else "fine"

    def enter(self,phase):
        self.phase,self.age,self.stable = phase,0,0

    def start(self,rgb):
        self.initial = [predict(rgb,s,self.scene["camera"],self.mode) for s in self.scene["slots"]]
        self.pose = self.initial[0].copy()

    def need_image(self):
        return not self.initial or (self.phase=="retry" and self.age>=7) or (
            self.phase=="retract" and self.age>=6) or (self.phase=="pull" and self.age%5==0)

    def need_gate(self):
        return self.visual is not None and self.arm!="no_visual_gate" and self.phase in (
            "carry","place","pull","approach") and self.age%5==0

    def relocalize(self,rgb):
        if self.mode=="coarse":
            return
        slot = self.scene["slots"][self.slot]
        fresh = predict(rgb,slot,self.scene["camera"],"dynamic")
        drift = fresh["grasp"]-self.initial[self.slot]["grasp"]
        if fresh["drawer"]:
            axis = self.pose["rot"][:,0]
            drift = axis*np.clip(drift@axis,0,.15)
        else:
            anchor,score = register(rgb,slot["source"],self.scene["camera"])
            if score>.82:
                drift = anchor-self.initial[self.slot]["center"]
            else:
                drift = np.clip(drift,[-.015,-.015,-.005],[.015,.015,.006])
        for key in ("grasp","center"):
            self.pose[key] = self.initial[self.slot][key]+drift

    def retry(self):
        if self.arm=="no_retry" or self.attempts>=2:
            return False
        self.retries += 1
        self.attempts += 1
        self.enter("retry")
        return True

    def act(self,p,rgb=None,dual=None):
        if not self.initial:
            self.start(rgb)
        self.step += 1
        self.age += 1
        phase = self.phase
        self.phase_counts[phase] += 1
        ee = p[:3].astype(float)
        speed = np.linalg.norm(ee-self.last) if self.last is not None else 0.
        self.last = ee.copy()
        width = abs(float(p[7]-p[8]))
        pose = self.pose
        src,dst,g = pose["center"],pose["dest"],pose["grasp"]
        drawer = pose["drawer"]
        multi = len(self.initial)>1
        axis = pose["rot"][:,0]
        goal,grip,yaw = ee.copy(),-1.,None
        if drawer:
            yaw = np.arctan2(axis[1],axis[0])-np.pi/2
        self.planner.observe(ee,float(p[7]),src,dst)
        if phase=="approach":
            goal = src+.07*axis+[0,0,.07] if drawer else g+[0,0,.13]
            if np.linalg.norm(ee-goal)<(.028 if drawer else .021) or self.age>32:
                self.enter("descend")
        elif phase=="descend":
            goal = g
            if np.linalg.norm(ee-goal)<.017 or self.age>27:
                self.enter("close")
        elif phase=="close":
            goal,grip = g,1.
            if self.age>=11:
                self.offset = np.clip(ee-src,-.09,.09)
                self.enter("pull" if drawer else "lift")
        elif phase=="pull":
            if rgb is not None:
                self.relocalize(rgb)
            grip = 1.
            goal = self.pose["center"]+.14*axis
            gap = np.linalg.norm(ee-self.pose["center"])
            if self.age>12 and gap>.10 and width<.009:
                self.retry()
            elif self.age>=49:
                self.retry()
        elif phase=="lift":
            grip = 1.
            lift = min(1.34,max(g[2]+.15,dst[2]+.16))
            goal = np.r_[g[:2],lift]
            # Thin bowl rims can be held even at nearly zero aperture.
            if self.age>10 and width<.006 and "bowl" not in self.language and self.retry():
                pass
            elif ee[2]>lift-.03 or self.age>25:
                self.height = max(ee[2],dst[2]+.15)
                self.enter("carry")
        elif phase in ("carry","place"):
            grip = 1.
            xy = dst[:2]+self.offset[:2]
            if multi:
                xy = xy+np.array([-.032 if self.slot==0 else .032,0.])
            if phase=="carry":
                goal = np.r_[xy,min(self.height,1.34)]
                if np.linalg.norm(ee[:2]-xy)<.024 or self.age>42:
                    self.enter("place")
            else:
                drop = .105 if "wine bottle" in self.language else .075 if "basket" in self.language else .052
                goal = np.r_[xy,dst[2]+drop]
                near = np.linalg.norm(ee-goal)<.023
                self.stable = self.stable+1 if near and speed<.006 else 0
                if (near and self.arm=="no_settle") or self.stable>=3 or self.age>=32:
                    self.release_point = goal
                    self.enter("release")
        elif phase=="release":
            goal = self.release_point
            if self.age>=(2 if self.arm=="no_settle" else 7):
                self.releases += 1
                self.enter("retract")
        elif phase=="retract":
            goal = self.release_point+[0,0,.10]
            if self.age>=7:
                source_visible = False
                if self.mode!="coarse":
                    slot = self.scene["slots"][self.slot]
                    anchor,score = register(rgb,slot["source"],self.scene["camera"])
                    source_visible = score>.88 and np.linalg.norm(anchor-src)<.03
                if source_visible and self.retry():
                    pass
                elif self.slot+1<len(self.initial):
                    self.slot += 1
                    self.pose = self.initial[self.slot].copy()
                    self.relocalize(rgb)
                    self.attempts = 0
                    self.enter("approach")
                else:
                    self.enter("done")
        elif phase=="retry":
            goal = src+.065*axis+[0,0,.065] if drawer else g+[0,0,.105]
            if self.age>=8:
                self.relocalize(rgb)
                self.enter("approach")
        a6 = self.planner.plan_se3_action(ee,goal,grip,src,dst,gain=1.65,
                                         ee_quat_xyzw=p[3:7],target_yaw=yaw)
        action = np.r_[a6,grip]
        if dual is not None:
            action,reason = self.visual.choose(action,goal,dual,self.language,p,self.step-1,phase,drawer)
            self.gates[reason] += 1
        return action
