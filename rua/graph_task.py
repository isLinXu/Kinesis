"""Closed-loop task graph execution in the isolated RGB-D simulator."""
import json
import math

from .stack_task import (Retrieval, BUFFER, GOAL, TRANSFER, survey, near, unique,
                         same, surfaces, record_task)
from .visual_pick import HOME, DT, Blocked, read_robot
from .task_graph import LIBRARY, compose, relations, decompose

SLOTS = [BUFFER,[-.135,-.055]]
ROUTES = [TRANSFER,[.185,-.045],None]
FAULTS = (None,"drop","double_drop","blind","neighbor","occlusion")


def camera(env,offset,fault,progress):
    if (fault=="blind" and progress) or (fault=="occlusion" and not offset):
        return []
    return surfaces(env.rgbd(offset=offset),offset,graph=True)


def choose_route(rows,target,failed):
    # Prefer an inspection stop. A direct carry is the last alternative.
    options = [p for p in ROUTES if p not in failed and
               (not p or all(r==target or not near(r,p,.085) for r in rows))]
    if not options:
        raise Blocked("routes_exhausted")
    return min(options,key=lambda p:math.dist(target["xy"],p)+math.dist(p,GOAL) if p else 10.)


def update(graph,rows,side,done,failed):
    nodes = graph["nodes"]
    for name,node in nodes.items():
        if node["rgb"] is None:
            continue
        obj = unique(rows,node)
        level = 1 if name in done else int(name.split("/")[1])
        if failed and name==f"{side}/1":
            if not near(obj,failed[-1],.05) or obj["level"]!=1:
                raise Blocked("unstable_target")
            node["xy"] = obj["xy"]
        elif not near(obj,node["xy"],.025 if name in done else .012) or obj["level"]!=level:
            raise Blocked("checkpoint_lost" if name in done else "neighbor_changed")
    for name,node in nodes.items():
        if node["rgb"] is None and not graph["blocked_by"][name]:
            matches = [r for r in rows if near(r,node["xy"]) and r["level"]==int(name.split("/")[1])]
            if len(matches)!=1 or any(same(matches[0],n) for n in nodes.values() if n["rgb"]):
                raise Blocked("hidden_target")
            node["rgb"] = matches[0]["rgb"]


def plan(io,selection,library,replans):
    rows = io.inspect(2)
    graph = relations(rows)
    goal = f"{selection}/1"
    done,failed = [],[]
    if any(near(r,p,.085) for r in rows for p in SLOTS+[GOAL]):
        raise Blocked("staging_occupied")
    while goal not in done:
        update(graph,rows,selection,done,failed)
        free = [p for p in SLOTS if not any(near(r,p,.085) for r in rows)]
        try:
            moves = decompose(graph,{goal:GOAL},free,done)
        except ValueError as err:
            raise Blocked(str(err)) from err
        remaining = [key for key,_ in moves]
        name,dest = moves[0]
        target = unique(rows,graph["nodes"][name])
        point = choose_route(rows,target,failed) if name==goal else None
        task = "uncover" if name!=goal else "resume_retrieval" if failed else "retrieve"
        actions = compose(library,point is not None)
        io.log.append(dict(task=task,tick=io.total,remaining=remaining,xy=target["xy"],
                           dest=dest,via=point,actions=actions,graph=json.loads(json.dumps(graph))))
        if not io.attempt(rows,target,dest,point,actions):
            if len(failed)>=replans:
                raise Blocked("retry_budget")
            failed.append(point)
            io.reset_grip(point)
            previous = None
            for _ in range(2):
                rows = io.inspect(2+len(done))
                update(graph,rows,selection,done,failed)
                obj = unique(rows,target)
                if previous and not near(obj,previous["xy"],.004):
                    raise Blocked("unstable_target")
                previous = obj
            continue
        graph["nodes"][name]["xy"] = dest
        for deps in graph["blocked_by"].values():
            if name in deps:
                deps.remove(name)
        done.append(name)
        io.progress = len(done)
        previous = None
        for _ in range(3 if name==goal else 1):
            rows = io.inspect(2+len(done)-int(name==goal))
            update(graph,rows,selection,done,[])
            obj = unique(rows,target)
            if previous and not near(obj,previous["xy"],.004):
                raise Blocked("still_moving")
            previous = obj
    io.log.append(dict(task="verified",tick=io.total,graph=graph))


class GraphJob(Retrieval):
    def inspect(self,count):
        self.move("settle",HOME,hold=4)
        frame = survey(self.camera,count)
        self.views.append(dict(frame,tick=self.total,expected=count))
        rows = frame["objects"]
        if len(rows)!=count:
            raise Blocked("incomplete_view")
        return rows

    def execute(self,selection):
        plan(self,selection,json.loads(LIBRARY.read_text()),self.replans)

    def attempt(self,rows,target,dest,point,actions):
        self.point,self.actions = point,actions
        try:
            self.transfer(rows,target,dest)
        except Blocked as err:
            if (str(err)!="lost_grip" or self.events[-1]["stage"]!="hold_check"
                    or self.read()["collision_warning"]):
                raise
            return False
        return True

    def reset_grip(self,point):
        self.move("reopen",self.read()["ee_pos"],1.,hold=10)
        self.move("retreat",[*point,.24])
        self.move("clear_view",HOME)

    def perform(self,xy,z,dest):
        self.play(self.actions,xy,z,dest,self.point)


def oracle(env,selection):
    for i,o in enumerate(env.objects.values()):
        side,level = divmod(i,env.depth)
        if side==selection:
            dest = GOAL if not level else SLOTS[env.depth-level-1]
            if math.dist(o.pos[:2],dest)>.025 or abs(o.pos[2]-.03)>.004:
                return False
        elif math.dist(o.pos,env.model.body(o.obj_id).pos)>.012:
            return False
        if o.grasped or math.hypot(*o.vel)>.025:
            return False
    return True


def run_graph(seed,selection,*,weights,world,contact,fault=None,runtime=False,replans=2):
    from .visual_scene import GraphPanda
    if type(selection) is not int or selection not in (0,1) or fault not in FAULTS or replans not in (0,1,2):
        raise ValueError("Invalid graph task")
    if runtime:
        from .runtime import RUARuntime
        rt = RUARuntime(physics="mujoco",visual_seed=seed,graph=True)
        env = rt.env
    else:
        env = GraphPanda(seed)
    moved = False
    def advance(cmd):
        nonlocal moved
        if job.events[-1]["stage"]=="hold_check" and sum(
                e["stage"]=="hold_check" for e in job.events)<={"drop":1,"double_drop":2}.get(fault,0):
            cmd.gripper_cmd = 1.
            cmd.source = "sim_grip_interruption"
        if fault=="neighbor" and job.progress and not moved:
            idx = (2-selection)*env.depth-1
            (rt if runtime else env).inject_disturbance("move_object",
                dict(obj_id=f"body_{idx}",x=.32 if not selection else -.32,y=.055))
            moved = True
        if runtime:
            rt.step_once(DT,visual_cmd=cmd)
        else:
            env.step(cmd,DT)
    job = GraphJob(lambda:read_robot(env),advance,lambda offset:camera(env,offset,fault,job.progress),
                   weights,world,contact,replans)
    job.budget = 1500
    r = job.run(selection)
    r.update(seed=seed,plan=job.log,fault=fault,completed=job.progress,settled=oracle(env,selection),
             side_views=sum(int("left" in f)+int("right" in f) for f in job.views))
    if runtime:
        record_task(rt,job,r,selection,fault)
    return r


class Evidence:
    """Run the planner on reconstructed observations and check the primitive stream."""
    def __init__(self,frames,events):
        self.frames = iter(frames)
        self.steps = [e for e in events if e["kind"]=="step"]
        self.total = 0
        self.log = []

    def inspect(self,count):
        f = next(self.frames)
        if f["tick"]!=self.total+4 or f["expected"]!=count or len(f["objects"])!=count:
            raise ValueError("invalid graph observation")
        if any(e["phase"]!="settle" for e in self.steps[self.total:f["tick"]]):
            raise ValueError("missing settle")
        self.total = f["tick"]
        return f["objects"]

    def consume(self,action):
        start = self.total
        while self.total<len(self.steps) and self.steps[self.total]["phase"]==action:
            self.total += 1
        if start==self.total:
            raise ValueError("missing primitive")
        return self.steps[self.total-1]["state"]["held"]

    def attempt(self,rows,target,dest,point,actions):
        for action in actions:
            held = self.consume(action)
            if action=="hold_check" and not held:
                return False
            if action in ("close","lift","carry","handoff","place") and not held:
                raise ValueError("missing grasp")
            if action=="release" and held:
                raise ValueError("missing release")
        return True

    def reset_grip(self,point):
        for action in ("reopen","retreat","clear_view"):
            self.consume(action)


def audit_graph(sim,check,tick,events):
    settled = oracle(sim,check["selection"])
    if check["success"]:
        trace = Evidence(check["views"],events)
        try:
            plan(trace,check["selection"],json.loads(LIBRARY.read_text()),2)
        except (StopIteration,Blocked,IndexError) as err:
            raise ValueError("incomplete task graph") from err
        if (not settled or trace.log!=check["plan"] or trace.total!=tick or
                next(trace.frames,None) is not None or check["reason"]!="verified"):
            raise ValueError("graph divergence")
    return dict(verified=check["success"],settled=settled,frames=len(check["views"]))
