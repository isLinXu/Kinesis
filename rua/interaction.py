"""Continuous MuJoCo episodes. No hardware transport or privileged policy inputs."""
import re
import math
import numpy as np
from .concave import survey
from .episode import Episode
from .visual_pick import Blocked, DT, HOME, picture
from .multitask import COLORS, SITES, STAGES, parse, TASKS
from .embodiment import ActionCommand


def program(text):
    if not isinstance(text,str) or len(text)>200:
        raise ValueError("invalid program")
    parts = re.split("[;；]",text)
    if not 1<=len(parts)<=6:
        raise ValueError("use one to six instructions")
    out = []
    for clause in parts:
        i,bits = parse(clause)
        if i>=3:
            raise ValueError("target not in scene")
        task = 4 if bits[6:8].sum() else int(bits[1]+bits[3])+2*int(bool(bits[4:6].sum()))
        out.append((clause,COLORS[i],task))
    return out


def camera(env):
    if getattr(env,"physics_version",None)==15:
        bgr,z,_ = env.rgbd(sparse=True)
    else:
        bgr,z,_ = env.rgbd()
        bgr,z = bgr[::3,::4],z[::3,::4]
    rgb = bgr[:,:,::-1].copy()
    depth = np.clip(np.rint(z*1000),0,2000).astype(np.uint16)
    return rgb,depth


def inputs(env,goal):
    return np.r_[env.ee_pos,env.ee_vel,env.gripper,np.ravel(env.pad_loads),goal].astype(np.float32)


def teacher(state,stage):
    p,v,g = state[:3],state[3:6],state[-3:]
    limit = .014 if stage in ("lift","carry","place") else .017
    delta = .86*(g-p)-.08*DT*v
    delta *= min(1.,limit/max(np.linalg.norm(delta),1e-8))
    return np.r_[delta,{"close":-1.,"release":1.}.get(stage,0.)]


class Session:
    direct = False
    budget = 2100
    parse_tasks = staticmethod(program)

    def __init__(self,seed,text,fault=None,*,actor=None,record=False,world=None):
        from .visual_scene import CompoundPanda
        self.tasks = self.parse_tasks(text)
        if fault not in (None,"miss","jam","blind","slip"):
            raise ValueError("invalid fault")
        self.seed,self.text,self.fault = seed,text,fault
        self.actor,self.record = actor,record
        self.env = (world or CompoundPanda)(seed)
        self.ep = Episode(physics_version=self.env.physics_version)
        self.ep.visual_seed = seed
        self.frames,self.samples,self.log,self.views = [],[],[],[]
        self.finished = 0
        self.retries = 0
        self.targets = {k:o.pos.copy() for k,o in self.env.objects.items()}
        self.frame = None
        self.grasps = []

    def drive(self,stage,goal,hold=0):
        env = self.env
        for i in range(100):
            tick = self.ep.tick
            if (hold and i==hold) or (not hold and i>=2 and math.dist(goal,env.ee_pos)<.006):
                return
            if tick>=self.budget:
                raise Blocked("step_budget")
            if self.fault=="blind" and tick>=8:
                raise Blocked("vision_lost")
            if stage in ("lift","carry","place") and not env.held_object_id:
                raise Blocked("lost_grip")
            if i==0 or tick-self.frame[0]>=12:
                self.frame = (tick,*camera(env))
                self.frames.append(self.frame)
            state = inputs(env,[] if self.direct else goal)
            if self.direct:
                action,goal = self.actor.act(self.frame,self.clause,state,stage,self.failed,i==0)
                if not np.isfinite(goal).all():
                    raise Blocked("invalid_prediction")
                if stage in ("approach","lower") and math.dist(goal[:2],self.pose["tcp"][:2])>.016:
                    raise Blocked("visual_disagreement")
            elif self.actor is None:
                action = teacher(state,stage)
            else:
                action = self.actor(self.frame,self.clause,state,stage)
            limit = .014 if stage in ("lift","carry","place") else .017
            if (not np.isfinite(action).all() or np.linalg.norm(action[:3])>limit+1e-6
                    or action[3]!={"close":-1,"release":1}.get(stage,0)):
                raise Blocked("invalid_action")
            if stage=="close" and self.failed:
                action = np.zeros(4)
            if stage=="lift" and self.slip and i>=1:
                # A simulated actuator opens against the commanded hold.
                action = np.array([0.,0.,0.,1.])
                self.failed = True
            cmd = ActionCommand(*map(float,action[:3]),gripper_cmd=float(action[3]),source="visual_sequence")
            cmd.rotation = self.pose["rotation"]
            obs = env.step(cmd,DT)
            obs["robot"]["state_source"] = "simulation"
            self.ep.step(DT,cmd,obs,None,{})
            e = self.ep.events[-1]
            e.update(skill="compound_grasp",phase=stage,target=list(goal),pads=env.pad_loads,
                     subtask=self.finished,frame_tick=self.frame[0])
            e["world"]["prediction"] = dict(model="sequence",ee=(state[:3]+action[:3]).tolist())
            if self.record:
                self.samples.append((len(self.frames)-1,self.clause,state,STAGES.index(stage),
                                     action,bool(env.held_object_id),list(env.ee_pos),self.failed))
            if env.collision_warning:
                raise Blocked("collision")
        raise Blocked("unreachable")

    def look(self,color):
        rows = survey(self.env,color)
        self.views.append(dict(tick=self.ep.tick,objects=list(rows.values())))
        return rows

    def check(self):
        for key,o in self.env.objects.items():
            if (math.dist(o.pos,self.targets[key])>(.022 if key in self.grasps else .010)
                    or math.hypot(*o.vel)>.025 or o.grasped):
                return False
        return True

    def schedule(self):
        return iter(self.tasks)

    def execute(self):
        for n,(clause,color,task) in enumerate(self.schedule()):
            self.clause = clause
            for attempt in range(2):
                rows = self.look(color)
                if self.actor is not None and not self.direct:
                    choice = self.actor.select(clause,rows)
                    if choice!=(color,task):
                        raise Blocked("grounding_conflict")
                    color,task = choice
                obj = rows[color]
                self.pose = obj["pose"]
                xy = obj["xy"]
                dest = xy if task==4 else SITES[task]
                if any(math.dist(dest,r["xy"])<.119 for k,r in rows.items() if k!=color):
                    raise Blocked("occupied_destination")
                self.slip = self.fault=="slip" and n==min(1,len(self.tasks)-1) and attempt==0
                self.failed = (n==min(1,len(self.tasks)-1) and
                               (self.fault=="jam" or self.fault=="miss" and attempt==0))
                self.log.append(dict(task="pick",tick=self.ep.tick,color=color,goal=TASKS[task],attempt=attempt))
                tcp = self.pose["tcp"]
                self.drive("approach",[*tcp[:2],.24])
                self.drive("lower",tcp)
                self.drive("close",tcp,9)
                release_at = tcp
                if self.env.held_object_id:
                    start = self.ep.tick
                    try:
                        self.drive("lift",[*tcp[:2],.245])
                        break
                    except Blocked as exc:
                        if str(exc)!="lost_grip" or self.env.ee_pos[2]>.095:
                            raise
                        release_at = list(self.env.ee_pos)
                        self.log.append(dict(task="slip",tick=self.ep.tick))
                self.failed = True
                self.drive("release",release_at,10)
                self.drive("retreat",[*tcp[:2],.245])
                self.drive("clear_view",HOME)
                if attempt:
                    raise Blocked("retry_exhausted")
                self.retries += 1
                self.log.append(dict(task="rescan",tick=self.ep.tick))
            drop = np.subtract(dest,xy)+tcp[:2]
            place = [*drop.tolist(),.061 if task!=4 else tcp[2]]
            self.drive("carry",[*place[:2],.245])
            self.drive("place",place)
            lift_end = self.ep.tick
            self.drive("release",place,10)
            if self.env.held_object_id:
                raise Blocked("release_failed")
            self.drive("retreat",[*place[:2],.25])
            self.drive("clear_view",HOME)
            for _ in range(3):
                self.drive("settle",HOME,4)
                after = self.look(None)
                if math.dist(after[color]["xy"],dest)>.022:
                    raise Blocked("placement_unverified")
            # Verification only. No simulator IDs or body transforms are given to the actor.
            key = f"body_{(COLORS.index(color)-self.seed)%3}"
            lifted = [e["state"] for e in self.ep.events if start<=e["tick"]<lift_end]
            if any(s["held"]!=key for s in lifted) or max(s["objects"][key][2] for s in lifted)<.17:
                raise Blocked("wrong_or_unlifted")
            if task!=4:
                self.targets[key] = [*dest,.03]
            self.grasps.append(key)
            if not self.check():
                raise Blocked("physical_verification")
            self.finished += 1
            self.log.append(dict(task="checkpoint",tick=self.ep.tick,color=color))

    def run(self):
        try:
            self.execute()
            reason = "verified"
        except Blocked as exc:
            reason = str(exc)
        ok = reason=="verified"
        self.ep.record("visual_result",prompt=self.text,success=ok,reason=reason,status="PASS" if ok else "FAIL",
                       fault=self.fault,views=self.views,plan=self.log,completed=self.finished,
                       policy="direct" if self.direct else "teacher" if self.actor is None else "neural")
        if self.direct:
            self.ep.events[-1]["masks"] = self.env.masks
        return dict(seed=self.seed,success=ok,reason=reason,steps=self.ep.tick,views=self.views,plan=self.log,
                    completed=self.finished,relocks=self.retries,episode=self.ep.export(),motion_authorized=False)


def neural_session(seed,text,fault=None):
    from .interaction_policy import Actor
    return Session(seed,text,fault,actor=Actor())


def experiment(seed,payload,create=neural_session):
    text = payload.get("prompt")
    session = create(seed,text,payload.get("fault"))
    if payload.get("action")=="preview":
        try:
            clause,color,task = next(session.schedule())
            rows = session.look(color)
            if not session.direct and session.actor.select(clause,rows)!=(color,task):
                raise ValueError("grounding conflict")
        except Blocked as exc:
            raise ValueError(str(exc)) from exc
        return dict(image=picture(session.env.rgbd()[0]),objects=list(rows.values()),
                    spec=dict(index=list(rows).index(color),task=TASKS[task],count=len(session.tasks)),
                    motion_authorized=False)
    if payload.get("action")!="run":
        raise ValueError("invalid sequence action")
    result = session.run()
    errors = [math.dist(e["state"]["ee"],e["world"]["prediction"]["ee"])
              for e in session.ep.events if e["kind"]=="step"]
    result.update(predicted_mm=round(1000*math.sqrt(sum(e*e for e in errors)/max(1,len(errors))),4),
                  after=None if session.fault=="blind" else picture(session.env.rgbd()[0]))
    return result


def audit(data):
    from .foundation_task import compare_trace
    if not data["events"] or data["events"][-1].get("kind")!="visual_result":
        raise ValueError("missing result")
    check = data["events"][-1]
    if check["policy"] not in ("teacher","neural"):
        raise ValueError("unknown policy")
    create = neural_session if check["policy"]=="neural" else Session
    session = create(data["visual_seed"],check["prompt"],check["fault"])
    result = session.run()
    compare_trace(data,result)
    return dict(verified=result["success"],settled=session.check(),completed=result["completed"],
                frames=len(session.frames),retries=session.retries)
