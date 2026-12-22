"""Closed-loop visual manipulation. Policy output is confined to a seeded simulator."""
import json
import math
from .vla_policy import DATA, choose
from .vla_geometry import perceive, reachable, clearance
from .visual_pick import VisualPick, read_robot, DT, HOME, Blocked, picture
from .stack_task import record_task

FAULTS = (None,"shift","obstacle","combined","blind")
BASE = dict(period=8,overpass=0.)


def validate(skill):
    if (set(skill)!={"period","overpass"} or type(skill["period"]) is not int
            or skill["period"] not in (2,4,8) or skill["overpass"] not in (0.,.34,.38)):
        raise ValueError("invalid visual skill")
    return skill


def observe(env,tick,fault,offset):
    if fault=="blind" and tick>=8:
        return dict(tick=tick,offset=offset,objects=[],obstacle=None,blind=True)
    return dict(tick=tick,offset=offset,**perceive(env.rgbd(offset=offset),offset))


class Servo(VisualPick):
    resolve = staticmethod(choose)
    trajectory = None

    def sense(self,stage):
        offset = 0. if self.total==0 or stage=="carry" else (.32 if self.read()["ee_pos"][0]>0 else -.32)
        frame = self.camera(self.total,offset)
        self.views.append(frame)
        if frame.get("blind"):
            raise Blocked("vision_lost")
        if self.action is None:
            return frame
        pos = self.read()["ee_pos"]
        if frame["obstacle"] is not None:
            self.obstacle = frame["obstacle"]
            if math.dist(pos,self.obstacle)<.165:
                raise Blocked("obstacle_close")
        target = next((r for r in frame["objects"] if r["color"]==self.action["color"]),None)
        if stage in ("approach","lower") and target is not None:
            gap = math.dist(self.pose["tcp"][:2],target["xy"])
            if gap>.095 or (gap>.012 and pos[2]<.145):
                raise Blocked("unsafe_shift")
            if gap>.012:
                reachable(target["pose"])
                self.pose = target["pose"]
                self.relocks += 1
                self.log.append(dict(task="retarget",tick=self.total,pose=self.pose))
            self.last_seen = self.total
        return frame

    def drive(self,stage,dest,*,grip=0.,hold=0,carrying=False):
        for i in range(95):
            if hold and i>=hold:
                return
            if self.total!=self.views[-1]["tick"] and (i==0 or (stage=="carry" and i==1) or self.total-self.views[-1]["tick"]>=self.skill["period"]):
                self.sense(stage)
            goal = list(dest)
            pos = self.read()["ee_pos"]
            if stage in ("approach","lower","close","lift"):
                goal[:2] = self.pose["tcp"][:2]
            if stage=="carry" and self.trajectory:
                goal = self.trajectory(pos,goal)
            elif stage=="carry" and self.obstacle is not None:
                gap = clearance(pos,goal,self.obstacle)
                if not self.raised and gap<.215:
                    if not self.skill["overpass"]:
                        raise Blocked("route_blocked")
                    self.raised = True
                    self.log.append(dict(task="overpass",tick=self.total,center=self.obstacle,clearance=round(clearance([round(x,4) for x in pos],dest,self.obstacle),5)))
                if self.raised:
                    goal[2] = self.skill["overpass"]
                    if pos[2]<goal[2]-.012:
                        goal[:2] = pos[:2]
                    if clearance(pos,goal,self.obstacle)<.165:
                        raise Blocked("route_blocked")
            if not hold and i>=2 and math.dist(pos,goal)<.006:
                return
            self.move(stage,goal,grip,hold=1,carrying=carrying)
        raise Blocked("unreachable")

    def execute(self,selection):
        frame = self.sense("init")
        self.action = self.resolve(self.prompt,frame["objects"])
        self.pose = frame["objects"][self.action["index"]]["pose"]
        reachable(self.pose)
        self.log.append(dict(task="pick",tick=0,action=self.action,pose=self.pose))
        dest = self.action["dest"]
        self.drive("approach",[0,0,.24])
        if self.total-self.last_seen>12:
            raise Blocked("stale_target")
        self.drive("lower",self.pose["tcp"])
        self.drive("close",self.pose["tcp"],grip=-1.,hold=9)
        if not self.read()["held_object"]:
            raise Blocked("no_contact")
        self.drive("lift",[0,0,.245],carrying=True)
        self.drive("carry",[*dest,.245],carrying=True)
        self.drive("place",[*dest,.061],carrying=True)
        self.drive("release",[*dest,.061],grip=1.,hold=10)
        if self.read()["held_object"]:
            raise Blocked("release_failed")
        home = [*HOME[:2],self.skill["overpass"]] if self.raised else HOME
        self.drive("retreat",[*dest,home[2] if self.raised else .25])
        self.drive("clear_view",home)
        for _ in range(3):
            self.drive("settle",home,hold=4)
            frame = self.camera(self.total,0.)
            for x in (0.,math.copysign(.32,dest[0])):
                if x:
                    frame = self.camera(self.total,x)
                match = [r for r in frame["objects"] if r["color"]==self.action["color"]]
                if len(match)==1 and math.dist(match[0]["xy"],dest)<=.022:
                    break
            self.views.append(frame)
            if len(match)!=1 or math.dist(match[0]["xy"],dest)>.022:
                raise Blocked("placement_unverified")
        self.log.append(dict(task="verified",tick=self.total))


def oracle(env,action):
    for i,obj in enumerate(env.objects.values()):
        target = [*action["dest"],.03] if i==action["index"] else env.model.body(obj.obj_id).pos
        if (math.dist(obj.pos,target)>(.022 if i==action["index"] else .01)
                or math.hypot(*obj.vel)>.025 or obj.grasped):
            return False
    return True


def run_vla(seed,prompt,weights,*,fault=None,skill=None):
    from .runtime import RUARuntime
    if fault not in FAULTS or weights is None:
        raise ValueError("invalid VLA trial")
    if skill is None:
        from .vla_learning import selected
        skill = selected(json.loads((DATA/"skill.json").read_text()))
    validate(skill)
    rt = RUARuntime(physics="mujoco",visual_seed=seed,vla=True)
    env = rt.env
    closest = 1.
    spawned = False
    def advance(cmd):
        nonlocal spawned,closest
        cmd.rotation = job.pose["rotation"]
        if fault in ("shift","combined") and job.total==5:
            idx = job.action["index"]
            rt.inject_disturbance("move_object",dict(obj_id=f"body_{idx}",x=.254 if idx else -.254,y=.11))
        if fault in ("obstacle","combined") and job.events[-1]["stage"]=="carry" and not spawned:
            rt.inject_disturbance("spawn_obstacle",dict(x=0.,y=0.,z=.128,oscillate=True))
            spawned = True
        rt.step_once(DT,visual_cmd=cmd)
        closest = min(closest,env.min_obstacle_clearance)
    job = Servo(lambda:read_robot(env),advance,lambda tick,x:observe(env,tick,fault,x),"mpc",weights)
    job.action,job.obstacle,job.raised,job.last_seen = None,None,False,0
    job.periodic,job.prompt,job.skill,job.log = False,prompt,skill,[]
    r = job.run(0)
    r.update(seed=seed,prompt=prompt,fault=fault,skill=skill,plan=job.log,clearance=closest,
             settled=oracle(env,job.action),selection=job.action["index"])
    record_task(rt,job,r,r["selection"],fault)
    for event in r["episode"]["events"]:
        if event["kind"]=="step":
            event["skill"] = "vla_grasp"
            event["world"]["prediction"]["model"] = "vla_mpc"
    r["episode"]["events"][-1].update(prompt=prompt,policy=skill)
    return r


def audit(env,check,events,tick):
    from itertools import groupby
    policy = validate(check["policy"])
    frames = check["views"]
    action = choose(check["prompt"],frames[0]["objects"])
    settled = oracle(env,action)
    step = [e for e in events if e["kind"]=="step"]
    if action["index"]!=check["selection"] or frames[0]["tick"]!=0 or frames[0]["offset"]!=0:
        raise ValueError("VLA selection mismatch")
    pose = frames[0]["objects"][action["index"]]["pose"]
    log = [dict(task="pick",tick=0,action=action,pose=pose)]
    seen = {f["tick"]:f for f in frames}
    last = 0
    obstacle = None
    raised = False
    for e in step:
        t = e["tick"]
        frame = seen.get(t)
        if frame:
            last = t
            if frame.get("blind"):
                raise ValueError("motion after vision loss")
            obstacle = frame["obstacle"] or obstacle
            for obj in frame["objects"]:
                if (e["phase"] in ("approach","lower") and obj["color"]==action["color"]
                        and math.dist(pose["tcp"][:2],obj["xy"])>.012):
                    pose = obj["pose"]
                    log.append(dict(task="retarget",tick=t,pose=pose))
        if t-last>=policy["period"] or e["command"]["rotation"]!=pose["rotation"]:
            raise ValueError("servo evidence mismatch")
        if e["phase"]=="carry" and not raised and obstacle and e["target"][2]>.3:
            pos = step[t-1]["state"]["ee"]
            gap = clearance(pos,[*action["dest"],.245],obstacle)
            if gap>.216 or e["target"][2]!=policy["overpass"]:
                raise ValueError("invalid overpass")
            log.append(dict(task="overpass",tick=t,center=obstacle,clearance=round(gap,5)))
            raised = True
    if check["success"]:
        disturbances = [e for e in events if e["kind"]=="disturbance"]
        expected = []
        if check["fault"] in ("shift","combined"):
            expected.append("move_object")
        if check["fault"] in ("obstacle","combined"):
            expected.append("spawn_obstacle")
        if [e["action"] for e in disturbances]!=expected:
            raise ValueError("VLA disturbance mismatch")
        for e in step:
            if e["phase"] in ("place","release") and e["target"][:2]!=action["dest"]:
                raise ValueError("destination mismatch")
            if e["phase"] in ("lift","carry") and e["state"]["held"]!=f"body_{action['index']}":
                raise ValueError("invalid grasp evidence")
        phases = [k for k,_ in groupby(e["phase"] for e in step)]
        if phases!=["approach","lower","close","lift","carry","place","release","retreat","clear_view","settle"]:
            raise ValueError("invalid VLA sequence")
        for f in frames[-3:]:
            if not any(r["color"]==action["color"] and math.dist(r["xy"],action["dest"])<=.022
                       for r in f["objects"]):
                raise ValueError("missing VLA placement")
        if not settled or frames[-1]["tick"]!=tick or check["reason"]!="verified":
            raise ValueError("invalid VLA success")
        log.append(dict(task="verified",tick=tick))
    if log!=check["plan"]:
        raise ValueError("VLA plan mismatch")
    return dict(verified=check["success"],settled=settled,frames=len(frames))
