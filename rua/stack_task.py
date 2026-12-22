"""Simulated retrieval from under a blocker, with verified subgoal checkpoints."""
import math
import numpy as np

from .instances import detect
from .object_world import Belief
from .table_tracks import TableTracks
from .visual_pick import VisualPick, Blocked, read_robot, picture, HOME, DT

BUFFER = [-.26,-.14]
GOAL = [.26,-.14]
TRANSFER = [.12,-.055]


def surfaces(image,offset=0.,graph=False):
    rows = []
    for r in detect(*image,0.,top_color=graph)["instances"]:
        h = r["height_m"]
        level = round(h/.06)
        if not 1<=level<=(3 if graph else 2) or abs(h-level*.06)>.004 or r["top_pixels"]<110:
            continue
        x,y,_ = r["surface_xyz"]
        rows.append(dict(xy=[round(x+offset,5),-y],height=.06*level,level=level,
                         rgb=r["rgb"],width=max(r["top_size"]),bbox=r["bbox"]))
    return sorted(rows,key=lambda r:r["xy"][0])


def same(row,ref):
    return math.dist(row["rgb"],ref["rgb"])<35


def unique(rows,ref):
    hits = [r for r in rows if same(r,ref)]
    if len(hits)!=1:
        raise Blocked("ambiguous_target")
    return hits[0]


def near(row,xy,tol=.012):
    return math.dist(row["xy"],xy)<=tol


def towers(rows):
    return [r for r in rows if r["level"]==2]


def oracle(env,side):
    base = side*3
    for i,o in enumerate(env.objects.values()):
        if i in (base,base+1):
            if not near(dict(xy=o.pos[:2]),GOAL if i==base else BUFFER,.025):
                return False
            if abs(o.pos[2]-.03)>.004 or o.grasped or math.hypot(*o.vel)>.025:
                return False
        elif math.dist(o.pos,env.model.body(o.obj_id).pos)>.012:
            return False
    return True


def survey(camera,count):
    rows = camera(0.)
    frame = dict(primary=rows)
    for key,offset in (("left",-.07),("right",.13)):
        if len(rows)>=count:
            break
        side = camera(offset)
        frame[key] = side
        rows = list(rows)
        for obj in side:
            if not any(same(obj,r) for r in rows):
                rows.append(obj)
    frame["objects"] = sorted(rows,key=lambda r:r["xy"][0])
    return frame


class Retrieval(VisualPick):
    def __init__(self,read,advance,camera,weights,world,contact,replans):
        super().__init__(read,advance,camera,"contact",weights,True,world,True,contact)
        self.periodic = False
        self.budget = 850
        self.replans = replans
        self.log = []
        self.progress = 0

    def inspect(self):
        self.move("settle",HOME,hold=4)
        frame = survey(self.camera,4+self.progress)
        frame["tick"] = self.total
        self.views.append(frame)
        rows = frame["objects"]
        if len(rows)!=4+self.progress:
            raise Blocked("incomplete_view")
        return rows

    def check_static(self,rows):
        for ref in self.protected:
            obj = unique(rows,ref)
            if not near(obj,ref["xy"]) or obj["level"]!=ref["level"]:
                raise Blocked("neighbor_changed")
        if self.progress:
            parked = unique(rows,self.cover)
            if parked["level"]!=1 or not near(parked,BUFFER,.025):
                raise Blocked("checkpoint_lost")

    def transfer(self,rows,target,dest):
        xy = target["xy"]
        z = .049+.06*(target["level"]-1)
        if abs(xy[0])>.36 or not -.22<xy[1]<.2:
            raise Blocked("outside_pick_region")
        self.tracks = TableTracks(rows,rows.index(target))
        self.belief = Belief(self.world,self.tracks)
        self.belief.state[self.tracks.selected,2] = target["height"]-.03
        self.belief.state[self.tracks.selected,7] = target["height"]-.03
        self.choice = None
        self.perform(xy,z,dest)

    def perform(self,xy,z,dest):
        point = TRANSFER if self.progress and not self.recovered else None
        actions = ["approach","lower","close","lift"]
        if point:
            actions.extend(["carry","handoff","hold_check"])
        self.play(actions+["carry","place","release","retreat","clear_view"],xy,z,dest,point)

    def play(self,actions,xy,z,dest,point):
        for action in actions:
            if action=="approach":
                self.move(action,[*xy,.24])
            elif action=="lower":
                self.move(action,[*xy,z])
            elif action=="close":
                self.move(action,[*xy,z],-1.,hold=9)
                if not self.read()["held_object"]:
                    raise Blocked("no_contact")
                self.belief.state[self.tracks.selected,7] = .03
            elif action=="lift":
                self.move(action,[*xy,.245],carrying=True)
            elif action=="carry":
                self.move(action,[*point,.245] if point else [*dest,.24],carrying=True)
            elif action=="handoff":
                self.move(action,[*point,.105],carrying=True)
            elif action=="hold_check":
                self.move(action,[*point,.105],hold=5,carrying=True)
                self.move("carry",[*point,.24],carrying=True)
                point = None
            elif action=="place":
                self.move(action,[*dest,.061],carrying=True)
            elif action=="release":
                self.move(action,[*dest,.061],1.,hold=10)
                if self.read()["held_object"]:
                    raise Blocked("release_failed")
            elif action=="retreat":
                self.move(action,[*dest,.24])
            elif action=="clear_view":
                self.move(action,HOME)
            else:
                raise ValueError("unknown action")

    def execute(self,selection):
        self.recovered = False
        rows = self.inspect()
        columns = towers(rows)
        if len(columns)!=2:
            raise Blocked("missing_stack")
        self.cover = columns[selection]
        self.protected = [r for r in rows if r!=self.cover]
        if any(near(r,p,.085) for r in rows for p in (BUFFER,GOAL,TRANSFER)):
            raise Blocked("staging_occupied")
        self.log.append(dict(task="uncover",tick=self.total,xy=self.cover["xy"]))
        self.transfer(rows,self.cover,BUFFER)
        self.progress = 1
        rows = self.inspect()
        self.check_static(rows)
        revealed = [r for r in rows if r["level"]==1 and near(r,self.cover["xy"])]
        if len(revealed)!=1 or same(revealed[0],self.cover):
            raise Blocked("hidden_target")
        target = revealed[0]
        self.log.append(dict(task="retrieve",tick=self.total,xy=target["xy"]))
        try:
            self.transfer(rows,target,GOAL)
        except Blocked as error:
            robot = self.read()
            if (not self.replans or str(error)!="lost_grip" or robot["collision_warning"]
                    or self.events[-1]["stage"]!="hold_check"):
                raise
            self.move("reopen",robot["ee_pos"],1.,hold=10)
            self.move("retreat",[*TRANSFER,.24])
            self.move("clear_view",HOME)
            last = None
            for _ in range(2):
                rows = self.inspect()
                self.check_static(rows)
                obj = unique(rows,target)
                if (obj["level"]!=1 or not near(obj,TRANSFER,.05)
                        or (last and not near(obj,last["xy"],.004))):
                    raise Blocked("unstable_target")
                last = obj
            self.recovered = True
            self.log.append(dict(task="resume_retrieval",tick=self.total,xy=obj["xy"]))
            self.transfer(rows,obj,GOAL)
        points = []
        for _ in range(3):
            rows = self.inspect()
            self.check_static(rows)
            obj = unique(rows,target)
            if obj["level"]!=1 or not near(obj,GOAL,.025):
                raise Blocked("placement_unverified")
            points.append(obj["xy"])
        if any(math.dist(x,points[0])>.004 for x in points):
            raise Blocked("still_moving")
        self.progress = 2
        self.log.append(dict(task="verified",tick=self.total))


def view(env,offset,fault,progress):
    if (fault=="occlusion" and not offset) or (fault=="blind" and progress):
        return []
    return surfaces(env.rgbd(offset=offset),offset)


def run_stack(seed,selection,*,weights,world,contact,fault=None,runtime=False):
    from .visual_scene import StackPanda
    if type(selection) is not int or selection not in (0,1) or fault not in (None,"occlusion","drop","blind","neighbor"):
        raise ValueError("Invalid stack task")
    if runtime:
        from .runtime import RUARuntime
        rt = RUARuntime(physics="mujoco",visual_seed=seed,stack=True)
        env = rt.env
    else:
        env = StackPanda(seed)
    interrupted = False
    def advance(cmd):
        nonlocal interrupted
        stage = job.events[-1]["stage"]
        if fault=="drop" and stage=="hold_check" and not job.recovered:
            cmd.gripper_cmd = 1.
            cmd.source = "sim_grip_interruption"
        if fault=="neighbor" and job.progress and not interrupted:
            (rt if runtime else env).inject_disturbance("move_object",dict(obj_id="body_2",x=-.33,y=.055))
            interrupted = True
        if runtime:
            rt.step_once(DT,visual_cmd=cmd)
        else:
            env.step(cmd,DT)
    job = Retrieval(lambda:read_robot(env),advance,lambda offset:view(env,offset,fault,job.progress),
                    weights,world,contact,getattr(contact,"skill",{}).get("replans",0))
    r = job.run(selection)
    r["side_views"] = sum(int("left" in f)+int("right" in f) for f in job.views)
    r.update(seed=seed,plan=job.log,fault=fault,completed=job.progress,settled=oracle(env,selection))
    if runtime:
        record_task(rt,job,r,selection,fault)
    return r


def record_task(rt,job,r,selection,fault):
    env = rt.env
    for e,s in zip((e for e in rt.episode.events if e["kind"]=="step"),job.samples):
        phase = next(p for p in reversed(job.events) if p["tick"]<=e["tick"])
        e.update(skill="stack_retrieval",phase=phase["stage"],target=phase["goal"],pads=s["robot"]["pads"])
        e["world"]["prediction"]=dict(model="stack",ee=s["path"][0],path=s["path"],
            objects=s.get("objects"),interaction=s.get("interaction"),risk=s.get("risk"))
    rt.episode.record("visual_result",selection=selection,success=r["success"],fault=fault,
        views=r["views"],plan=job.log,reason=r["reason"],status="PASS" if r["success"] else "FAIL")
    r["episode"] = rt.episode.export()
    r["after"] = None if fault=="blind" else picture(env.rgbd()[0])



def audit_task(sim,check,tick):
    """Require two independently settled bodies and the visual subgoal sequence."""
    frames = check["views"]
    settled = oracle(sim,check["selection"])
    if check["success"]:
        if not settled or len(frames) not in (5,7) or frames[-1]["tick"]!=tick or check["reason"]!="verified":
            raise ValueError("Invalid stack claim")
        initial = frames[0]["objects"]
        try:
            cover = towers(initial)[check["selection"]]
            exposed = [r for r in frames[1]["objects"] if near(r,cover["xy"]) and r["level"]==1]
            if len(exposed)!=1 or same(exposed[0],cover):
                raise ValueError("Missing stack reveal")
            expected = [dict(task="uncover",tick=frames[0]["tick"],xy=cover["xy"]),
                        dict(task="retrieve",tick=frames[1]["tick"],xy=exposed[0]["xy"])]
            points = []
            for j,f in enumerate(frames[1:],1):
                rows = f["objects"]
                for ref in initial:
                    obj = unique(rows,ref)
                    if ref==cover:
                        if not near(obj,BUFFER,.025) or obj["level"]!=1:
                            raise ValueError("Invalid parking evidence")
                    elif not near(obj,ref["xy"]) or obj["level"]!=ref["level"]:
                        raise ValueError("Neighbor divergence")
                obj = unique(rows,exposed[0])
                if j>=len(frames)-3:
                    if not near(obj,GOAL,.025) or obj["level"]!=1:
                        raise ValueError("Invalid retrieval evidence")
                    points.append(obj["xy"])
                elif j>1:
                    if not near(obj,TRANSFER,.05) or obj["level"]!=1:
                        raise ValueError("Invalid resume evidence")
                    if j==3:
                        if not near(obj,unique(frames[2]["objects"],exposed[0])["xy"],.004):
                            raise ValueError("Moving target")
                        expected.append(dict(task="resume_retrieval",tick=f["tick"],xy=obj["xy"]))
            expected.append(dict(task="verified",tick=tick))
            if expected!=check["plan"] or any(math.dist(x,points[0])>.004 for x in points):
                raise ValueError("Stack plan divergence")
        except (IndexError,Blocked) as err:
            raise ValueError("Invalid stack evidence") from err
    return dict(verified=check["success"],settled=settled,frames=len(frames))
