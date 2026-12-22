"""Version 17. Learned action proposals constrained to a verified local pose servo."""
import json
import numpy as np
from .interaction import Session
from .volume_task import VolumeSession,Controller,RESULTS,experiment as volume_experiment
from .multitask import SITES,prompt
from .volume_world import overhead
from .pose_world import TiltedWorld,reconstruct
from .unified_vla import Inference
from .visual_pick import Blocked,HOME
from .vla_geometry import reachable


def constrain(reference,proposal,limit):
    if not np.isfinite(proposal).all():
        raise Blocked("invalid_proposal")
    d = np.linalg.norm(reference)
    p = np.linalg.norm(proposal)
    if d<.004 or p<1e-6 or reference@proposal<.85*d*p:
        return reference,False
    move = reference+.4*(proposal-reference)
    return move*min(1.,limit/max(1e-8,np.linalg.norm(move))),True


class TransferController(Controller):
    def __init__(self,model):
        self.events = json.loads((RESULTS/"events.json").read_text())
        self.net = model
        self.calls = self.accepted = 0

    def prepare(self,clause,row,xyz,cloud):
        from .direct_vla import tokens
        self.color,self.intent = tokens(clause)
        self.text = prompt(self.color,self.intent,True)
        self.pose = row["pose"]
        try:
            reachable(self.pose)
        except Blocked:
            # A parallel jaw has a second, physically equivalent wrist solution.
            flipped = np.array(self.pose["rotation"])@np.diag([-1.,-1.,1.])
            self.pose = dict(self.pose,rotation=flipped.tolist())
            reachable(self.pose)
        self.rotation = self.pose["rotation"]
        self.tcp = np.asarray(self.pose["tcp"])
        self.slip_limit = self.tcp[2]+.038
        self.photo = overhead(cloud)[:,:,::-1].copy()
        self.points = xyz
        self.previous = None
        self.phase = self.elapsed = 0
        self.recovering = False

    def step(self,state):
        in_place = self.recovering or self.intent==4
        # Release just above a tilted support so contact does not unload a pad
        # before the release phase. Never raise the recovery return height.
        drop = self.tcp.copy() if in_place else np.r_[SITES[self.intent],.061]
        if in_place and not self.recovering:
            drop -= np.array(self.pose["rotation"])[:,2]*.009
        if self.phase>=4 and not in_place:
            jaw = np.array(self.pose["rotation"])[:,1].copy()
            jaw[2] = 0.
            jaw /= np.linalg.norm(jaw)
            down = np.array([0.,0.,-1.])
            self.rotation = np.column_stack([np.cross(jaw,down),jaw,down]).tolist()
        pickup = [*self.tcp[:2],.245]
        goals = [pickup,self.tcp,self.tcp,pickup,[*drop[:2],.245],drop,drop,
                 [*drop[:2],.25],HOME,HOME]
        self.target = list(map(float,goals[self.phase]))
        result = self.net.predict("panda_sim",self.photo,self.text,state,self.previous,self.points)
        self.previous = state.copy()
        limit = .014 if self.phase in (3,4,5) else .017
        ref = .86*(self.target-state[:3])-.0032*state[3:6]
        ref *= min(1.,limit/max(1e-8,np.linalg.norm(ref)))
        move,used = constrain(ref,result["action"][0,:3],limit)
        self.accepted += int(used)
        self.calls += 1
        self.elapsed += 1
        return np.r_[move,{2:-1.,6:1.}.get(self.phase,0.)]


class TransferSession(VolumeSession):
    def __init__(self,seed,text,fault=None,poses=None,occlusion="bars",model=None):
        if occlusion not in ("clear","bars","opaque","transient"):
            raise ValueError("invalid visibility")
        self.visibility = occlusion
        self.occlusion = "bars" if occlusion=="transient" else occlusion
        self.scans = 0
        Session.__init__(self,seed,text,fault,actor=TransferController(model or Inference()),
                         world=lambda i:TiltedWorld(i,poses))

    def look(self,color):
        initial = "opaque" if self.visibility=="transient" and not self.scans else self.occlusion
        self.scans += 1
        try:
            rows,xyz,self.cloud = reconstruct(self.env,initial)
        except Blocked as exc:
            self.log.append(dict(task="change_view",tick=self.ep.tick,reason=str(exc)))
            rows,xyz,self.cloud = reconstruct(self.env,self.occlusion,extra=True)
        self.views.append(dict(tick=self.ep.tick,objects=list(rows.values())))
        if color is not None:
            self.actor.prepare(self.clause,rows[color],xyz[color],self.cloud)
        return rows

    def run(self):
        result = super().run()
        self.ep.events[-1].update(policy="unified",poses=self.env.poses,occlusion=self.visibility,
                                  proposals=self.actor.calls,accepted=self.actor.accepted,checkpoint=self.actor.net.checkpoint)
        result.update(proposals=self.actor.calls,accepted=self.actor.accepted,checkpoint=self.actor.net.checkpoint)
        return result


def experiment(seed,payload):
    if "volumes" in payload:
        raise ValueError("use poses in unified mode")
    return volume_experiment(seed,dict(payload,volumes=payload.get("poses")),TransferSession)


def audit(data):
    from .foundation_task import compare_trace
    if not data["events"] or data["events"][-1].get("policy")!="unified":
        raise ValueError("missing unified result")
    last = data["events"][-1]
    s = TransferSession(data["visual_seed"],last["prompt"],last["fault"],last["poses"],last["occlusion"])
    if last.get("checkpoint")!=s.actor.net.checkpoint:
        raise ValueError("wrong policy checkpoint")
    result = s.run()
    compare_trace(data,result)
    return dict(verified=result["success"],completed=s.finished,settled=s.check(),
                frames=sum(v["objects"][0]["views"] for v in s.views),retries=s.retries,
                accepted=s.actor.accepted)
