"""Simulation-only volume manipulation with a learned recurrent option controller."""
import json
import math
import numpy as np
import torch
from .direct_vla import DATA,DirectActor,tokens
from .embodiment import ActionCommand
from .goal_session import GoalSession
from .interaction import Session,inputs
from .multitask import COLORS,SITES,STAGES,TASKS
from .visual_pick import Blocked,picture
from .volume_world import VolumeWorld,observe,view,overhead

RESULTS = DATA.parent/"phase21"


class Controller(DirectActor):
    def __init__(self):
        super().__init__()
        self.events = json.loads((RESULTS/"events.json").read_text())

    def begin(self,cloud,clause,row):
        self.cloud = torch.from_numpy(cloud[None])
        self.color,self.intent = tokens(clause)
        self.phase = self.elapsed = 0
        self.recovering = False
        angle = row["theta"]*self.events["yaw_scale"]
        c,s = math.cos(angle),math.sin(angle)
        self.rotation = [[-s,c,0.],[c,s,0.],[0.,0.,-1.]]
        if not .029<row["pose"]["aperture"]<.057 or row["support"]<40 or row["gap"]>.006:
            raise Blocked("no_supported_grasp")

    @torch.inference_mode()
    def step(self,state):
        text = torch.tensor([[self.color,4 if self.recovering else self.intent]])
        delta,grip,latent = self.net(self.cloud,text,torch.tensor([0]),
                                     torch.from_numpy(state[None]),torch.tensor([self.phase]))
        self.calls += 1
        self.elapsed += 1
        self.target = latent[0].tolist()
        return np.r_[delta[0].numpy(),int(grip.argmax())-1]

    def update(self,pos,contact):
        _,feature,threshold = self.events["rules"][self.phase]
        value = self.elapsed if feature==2 else -math.dist(self.target,pos)
        lost = self.phase==3 and not contact
        if lost and pos[2]>getattr(self,"slip_limit",.095):
            raise Blocked("high_slip")
        if lost or value>=threshold:
            if lost or (self.phase==2 and not contact):
                self.recovering = True
                self.phase = 6
            else:
                self.phase += 1
            self.elapsed = 0
        if self.elapsed>=100:
            raise Blocked("stalled_policy")


class VolumeSession(GoalSession):
    def __init__(self,seed,text,fault=None,masks=None,occlusion="bars"):
        if occlusion not in ("bars","clear","opaque"):
            raise ValueError("invalid occlusion")
        self.occlusion = occlusion
        Session.__init__(self,seed,text,fault,actor=Controller(),world=lambda i:VolumeWorld(i,masks))

    def look(self,color):
        rows,self.cloud = observe(self.env,self.occlusion)
        self.views.append(dict(tick=self.ep.tick,objects=list(rows.values())))
        if color is not None:
            self.actor.begin(self.cloud,self.clause,rows[color])
        return rows

    def attempt(self,color,task,attempt):
        actor,env = self.actor,self.env
        rows = self.look(color)
        dest = rows[color]["xy"] if task==4 else SITES[task]
        if any(math.dist(dest,r["xy"])<.119 for k,r in rows.items() if k!=color):
            raise Blocked("occupied_destination")
        inject = self.finished==min(1,len(self.tasks)-1)
        key = f"body_{(COLORS.index(color)-self.seed)%3}"
        self.log.append(dict(task="pick",tick=self.ep.tick,color=color,goal=TASKS[task],attempt=attempt))
        peak = 0.
        while actor.phase<len(STAGES):
            if self.ep.tick>=self.budget:
                raise Blocked("step_budget")
            if self.fault=="blind" and self.ep.tick>=8:
                raise Blocked("vision_lost")
            phase = actor.phase
            state = inputs(env,[])
            action = actor.step(state)
            if (not np.isfinite(action).all() or not np.isfinite(actor.target).all()
                    or np.linalg.norm(action[:3])>.017001 or action[3]!={2:-1,6:1}.get(phase,0)):
                raise Blocked("invalid_action")
            if phase in (0,1) and math.dist(actor.target[:2],rows[color]["xy"])>.016:
                raise Blocked("target_disagreement")
            if inject and phase==2 and (self.fault=="jam" or (self.fault=="miss" and not attempt)):
                action[3] = 0.
            if inject and phase==3 and self.fault=="slip" and not attempt and actor.elapsed>=2:
                action = np.array([0.,0.,0.,1.])
            cmd = ActionCommand(*map(float,action[:3]),gripper_cmd=float(action[3]),source="volume")
            cmd.rotation = actor.rotation
            obs = env.step(cmd,.04)
            obs["robot"]["state_source"] = "simulation"
            self.ep.step(.04,cmd,obs,None,{})
            e = self.ep.events[-1]
            e.update(skill="volume",phase=STAGES[phase],target=actor.target,pads=env.pad_loads,
                     subtask=self.finished,frame_tick=self.views[-1]["tick"])
            e["world"]["prediction"] = dict(model="volume",ee=(state[:3]+action[:3]).tolist())
            if env.collision_warning:
                raise Blocked("collision")
            # The policy uses pad readings. Object IDs are checked only by the verifier.
            contact = min(pair[0] for pair in env.pad_loads)>.12
            if phase in (3,4,5):
                if env.held_object_id and env.held_object_id!=key:
                    raise Blocked("wrong_object")
                if phase!=3 and env.held_object_id!=key:
                    raise Blocked("lost_grip")
                if env.held_object_id==key:
                    peak = max(peak,env.objects[key].pos[2])
                if phase==3 and not contact:
                    self.log.append(dict(task="slip",tick=self.ep.tick))
            actor.update(env.ee_pos,contact)
            if phase==6 and actor.phase==7 and env.held_object_id:
                raise Blocked("release_failed")
        if actor.recovering:
            return False
        after = self.look(None)
        if peak<.17 or math.dist(after[color]["xy"],dest)>.022:
            raise Blocked("placement_unverified")
        if task!=4:
            self.targets[key] = [*dest,.03]
        self.grasps.append(key)
        if not self.check():
            raise Blocked("physical_verification")
        self.finished += 1
        self.log.append(dict(task="checkpoint",tick=self.ep.tick,color=color))
        return True

    def execute(self):
        for clause,color,task in self.schedule():
            self.clause = clause
            if self.attempt(color,task,0):
                continue
            self.retries += 1
            self.log.append(dict(task="rescan",tick=self.ep.tick))
            if not self.attempt(color,task,1):
                raise Blocked("retry_exhausted")

    def run(self):
        result = super().run()
        self.ep.events[-1].update(policy="volume",occlusion=self.occlusion)
        return result


def experiment(seed,payload,create=VolumeSession):
    s = create(seed,payload.get("prompt"),payload.get("fault"),payload.get("volumes"),
                      payload.get("occlusion","bars"))
    if payload.get("action")=="preview":
        try:
            s.clause,color,task = next(s.schedule())
            rows = s.look(color)
        except Blocked as exc:
            raise ValueError(str(exc)) from exc
        return dict(objects=list(rows.values()),image=picture(view(s.env,0.,s.occlusion)[0]),
                    spec=dict(index=list(rows).index(color),task=TASKS[task],count=len(s.tasks)),
                    motion_authorized=False)
    if payload.get("action")!="run":
        raise ValueError("invalid action")
    result = s.run()
    errors = [math.dist(e["state"]["ee"],e["world"]["prediction"]["ee"]) for e in s.ep.events if e["kind"]=="step"]
    result.update(predicted_mm=round(1000*math.sqrt(sum(e*e for e in errors)/max(1,len(errors))),4),
                  after=picture(overhead(s.cloud)) if result["success"] else None)
    return result


def audit(data):
    from .foundation_task import compare_trace
    if not data["events"] or data["events"][-1].get("policy")!="volume":
        raise ValueError("missing volume result")
    last = data["events"][-1]
    s = VolumeSession(data["visual_seed"],last["prompt"],last["fault"],last["masks"],last["occlusion"])
    r = s.run()
    compare_trace(data,r)
    return dict(verified=r["success"],completed=s.finished,settled=s.check(),
                frames=sum(v["objects"][0]["views"] for v in s.views),retries=s.retries)
