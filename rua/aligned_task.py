"""Simulation-only body-frame proposals, active visual re-lock and constrained wrist fusion."""
import re
import numpy as np
from scipy.spatial.transform import Rotation
from .aligned_vla import Predictor
from .goal_session import order,groups
from .interaction import Session
from .multitask import COLORS
from .pose_world import TiltedWorld,reconstruct
from .transfer_task import TransferController,TransferSession
from .visual_pick import Blocked
from .volume_task import experiment as volume_experiment

REFERENCE = re.compile(r"最左(?:边|侧)?|最右(?:边|侧)?|中间|\b(?:leftmost|rightmost|middle)\b",re.I)


def resolve(text,rows):
    ordered = sorted(rows,key=lambda k:rows[k]["xy"][0])
    def replace(match):
        key = match[0].lower()
        n = 0 if "左" in key or key=="leftmost" else 2 if "右" in key or key=="rightmost" else 1
        if any(abs(rows[k]["xy"][0]-rows[ordered[n]]["xy"][0])<.04 for k in ordered if k!=ordered[n]):
            raise Blocked("ambiguous_position")
        return " "+ordered[n]+" "
    if re.search(r"拒绝|禁止|取消|不|别|\b(?:avoid|skip|cancel|never|without|do not|don't)\b",text,re.I):
        raise ValueError("negative instruction")
    for part in text.split("+"):
        if REFERENCE.search(part) and (len(REFERENCE.findall(part))>1 or
                re.search(r"红|蓝|绿|黄|\b(?:red|blue|green|yellow)\b",part,re.I)):
            raise ValueError("conflicting references")
    s = REFERENCE.sub(replace,text)
    s = re.sub(r"\b(?:examine|check|review)\b|查看|检视|查验"," inspect ",s,flags=re.I)
    return re.sub(r"\b(?:transport|relocate|deliver|carry)\b|转运|安置"," move ",s,flags=re.I)


def wrist(reference,current,delta):
    reference = np.asarray(reference)
    if not np.isfinite(delta).all():
        raise Blocked("invalid_wrist")
    residual = Rotation.from_matrix(current.T@reference).as_rotvec()
    if np.linalg.norm(residual)<.015 or residual@delta<=0:
        return reference,False
    # Predicted and geometric rotations are in the measured tool frame.
    correction = .12*(delta-residual)
    correction *= min(1.,.025/max(1e-9,np.linalg.norm(correction)))
    return current@Rotation.from_rotvec(residual+correction).as_matrix(),True


def loaded_transition(start,goal,elapsed):
    # Smoothstep levels the wrist over 400 ms before accelerating to cruise.
    t = min(1.,elapsed/10)
    fraction = t*t*(3.-2.*t)
    base = np.asarray(start)
    delta = Rotation.from_matrix(base.T@goal).as_rotvec()
    rotation = base@Rotation.from_rotvec(fraction*delta).as_matrix()
    limit = .008+.001*min(6,max(0,elapsed-10))
    return rotation.tolist(),limit


class FeedbackWorld(TiltedWorld):
    PHYSICS_VERSION = physics_version = 18

    def turn(self,color):
        # Fault injector only. Reacquisition never reads simulator transforms.
        import mujoco
        key = f"body_{(COLORS.index(color)-self.seed)%3}"
        joint = self.data.joint(key)
        rot = Rotation.from_quat(np.roll(joint.qpos[3:],-1))
        joint.qpos[3:] = np.roll((rot*Rotation.from_euler("z",19,degrees=True)).as_quat(),1)
        joint.qvel[:] = 0.
        mujoco.mj_forward(self.model,self.data)


class FeedbackController(TransferController):
    def __init__(self,session,model):
        super().__init__(model)
        self.session = session
        self.rotations = 0
        self.relocks = 0
        self.injected = False

    def refresh(self):
        s = self.session
        color = COLORS[self.color]
        if s.fault=="turn" and not self.injected:
            s.env.turn(color)
            self.injected = True
        try:
            rows,xyz,cloud = reconstruct(s.env,s.occlusion)
        except Blocked:
            rows,xyz,cloud = reconstruct(s.env,s.occlusion,extra=True)
        row = rows[color]
        a = np.array(self.pose["rotation"])[:,1]
        b = np.array(row["pose"]["rotation"])[:,1]
        angle = float(np.rad2deg(np.arccos(np.clip(abs(a@b),0.,1.))))
        drift = float(np.linalg.norm(self.tcp-row["pose"]["tcp"]))
        s.views.append(dict(tick=s.ep.tick,objects=list(rows.values())))
        s.cloud = cloud
        if drift>.04:
            raise Blocked("target_displaced")
        if angle>5 or drift>.004:
            self.relocks += 1
            s.log.append(dict(task="reorient",tick=s.ep.tick,color=color,angle=angle,drift=drift))
        # Keep the internal clock and causal state as this is the same attempt.
        elapsed,prev = self.elapsed,self.previous
        self.prepare(s.clause,row,xyz[color],cloud)
        self.elapsed,self.previous = elapsed,prev

    def step(self,state):
        if self.phase==0 and self.elapsed==3:
            self.refresh()
        self.rotation = self.pose["rotation"]
        action = super().step(state)
        # Avoid a lateral impulse while leveling a loaded tilted grasp.
        if self.phase==4:
            self.rotation,limit = loaded_transition(self.pose["rotation"],self.rotation,self.elapsed)
            action[:3] *= min(1.,limit/max(np.linalg.norm(action[:3]),1e-8))
        if self.phase in (0,4,8):
            R,used = wrist(self.rotation,self.session.env.tcp_rotation,self.net.delta[3:])
            self.rotation = R.tolist()
            self.rotations += int(used)
        return action


class Adapter:
    def __init__(self,env):
        self.model = Predictor()
        self.checkpoint = self.model.checkpoint
        self.env = env

    def predict(self,*args):
        r = self.model.predict(*args)
        self.delta = r["body_delta"]
        # 5 simulation control intervals per prediction.
        r["action"][0,:3] = .65*r["action"][0,:3]+.35*(self.env.tcp_rotation@self.delta[:3])/5
        return r


class AlignedSession(TransferSession):
    def parse_tasks(self,text):
        if not isinstance(text,str) or not 1<=len(text)<=500:
            raise ValueError("invalid task")
        self.batches = re.split("[;；]",text)
        count = sum(len(part.split("+")) for part in self.batches)
        if count>12:
            raise ValueError("too many goals")
        # Check the entire program before the first simulation command.
        dummy = {k:{"xy":[i*.2,0.]} for i,k in enumerate(COLORS[:3])}
        for part in self.batches:
            for clause in part.split("+"):
                groups(resolve(clause,dummy))
        return [None]*count

    def __init__(self,seed,text,fault=None,poses=None,occlusion="bars"):
        if occlusion not in ("bars","clear","opaque","transient"):
            raise ValueError("invalid visibility")
        self.visibility = occlusion
        self.occlusion = "bars" if occlusion=="transient" else occlusion
        self.scans = 0
        Session.__init__(self,seed,text,None if fault=="turn" else fault,
                         world=lambda i:FeedbackWorld(i,poses))
        self.fault = fault
        self.actor = FeedbackController(self,Adapter(self.env))

    def schedule(self):
        for n,batch in enumerate(self.batches):
            rows = self.look(None)
            try:
                pending = groups(resolve(batch,rows))[0]
            except ValueError as exc:
                # Relative and named goals can bind to the same object after a move.
                raise Blocked("grounding_conflict") from exc
            while pending:
                xy = {k:v["xy"] for k,v in rows.items()}
                _,plan = order(pending,xy,self.env.ee_pos[:2])
                if not plan:
                    raise Blocked("no_feasible_order")
                self.log.append(dict(task="plan",group=n,tick=self.ep.tick,order=[j[1] for j in plan]))
                yield plan[0]
                pending.remove(plan[0])
                if pending:
                    rows = self.look(None)

    def run(self):
        r = super().run()
        counts = dict(reoriented=self.actor.relocks,wrist_steps=self.actor.rotations)
        self.ep.events[-1].update(policy="aligned",**counts)
        r.update(**counts)
        return r


def experiment(seed,payload):
    if "volumes" in payload:
        raise ValueError("use poses for aligned sessions")
    return volume_experiment(seed,dict(payload,volumes=payload.get("poses")),AlignedSession)


def audit(data):
    from .foundation_task import compare_trace
    if not data["events"] or data["events"][-1].get("policy")!="aligned":
        raise ValueError("missing aligned result")
    last = data["events"][-1]
    s = AlignedSession(data["visual_seed"],last["prompt"],last["fault"],last["poses"],last["occlusion"])
    if last.get("checkpoint")!=s.actor.net.checkpoint:
        raise ValueError("wrong policy checkpoint")
    r = s.run()
    compare_trace(data,r)
    return dict(verified=r["success"],completed=s.finished,settled=s.check(),retries=s.retries,
                frames=sum(v["objects"][0]["views"] for v in s.views),
                accepted=s.actor.accepted,wrist_steps=s.actor.rotations,reoriented=s.actor.relocks)
