"""Multi-object rearrangement with observation-driven checkpoint invalidation."""
import json
import math

from .graph_task import GraphJob, Evidence, camera
from .spatial import KEYS, SITES, SPARE, assign, default_goals, route, observe, holds
from .stack_task import record_task, near, unique
from .task_graph import LIBRARY, compose
from .visual_pick import Blocked, DT, read_robot

FAULTS = (None,"shift","occlusion","blind")


def execute(io,goals,skill,program=None):
    rows = io.inspect(2)
    if any(r["level"]!=2 for r in rows):
        raise Blocked("missing_stack")
    for row in rows:
        unique(rows,row)
    objects = dict(zip(("L1","R1"),rows))
    layout = assign(goals,{k:objects[k[0]+"1"]["xy"] for k in KEYS})
    actions = program or compose(json.loads(LIBRARY.read_text()))
    for _ in range(9):
        moves = route(objects,layout)
        if not moves:
            for _ in range(2):
                rows = io.inspect(4)
                for name,obj in objects.items():
                    r = unique(rows,obj)
                    if r["level"]!=1 or not near(r,obj["xy"],.004) or not near(r,SITES[layout[name]],.025):
                        raise Blocked("unstable_goal")
                if not all(holds(unique(rows,objects[a])["xy"],rel,unique(rows,objects[b])["xy"])
                           for a,rel,b in goals):
                    raise Blocked("goal_violation")
            io.log.append(dict(task="verified",tick=io.total,layout=layout))
            return
        name,site = moves[0]
        dest = (SITES+[SPARE])[site]
        target = objects[name]
        if any(near(r,dest,.085) for r in rows if r!=target):
            raise Blocked("occupied")
        entry = dict(task="place",tick=io.total,name=name,xy=target["xy"],dest=dest,
                     remaining=moves,layout=layout,actions=actions)
        io.log.append(entry)
        if not io.attempt(rows,target,dest,None,actions):
            raise Blocked("lost_grip")
        io.progress += 1
        rows = io.inspect(len(objects)+int(target["level"]==2))
        updated,support = observe(objects,rows,name,skill)
        if not near(updated[name],dest,.025):
            raise Blocked("missed_site")
        changed = [k for k,r in objects.items() if k!=name and not near(updated[k],r["xy"])]
        if changed:
            if any(updated[k]["level"]!=1 for k in changed):
                raise Blocked("stack_moved")
            rows = io.inspect(len(updated))
            for obj in updated.values():
                stable = unique(rows,obj)
                if not near(stable,obj["xy"],.004) or stable["level"]!=obj["level"]:
                    raise Blocked("unstable_scene")
            updated = {k:unique(rows,obj) for k,obj in updated.items()}
        entry.update(changed=changed,support=support)
        objects = updated
    raise Blocked("planning_budget")


class Rearrange(GraphJob):
    def execute(self,selection):
        execute(self,self.goals,self.skill,self.program)


def oracle(env,goals,layout):
    if not layout:
        return False
    positions = {}
    for key,obj in zip(KEYS,env.objects.values()):
        positions[key] = obj.pos[:2]
        if (math.dist(obj.pos[:2],SITES[layout[key]])>.025 or abs(obj.pos[2]-.03)>.004
                or obj.grasped or math.hypot(*obj.vel)>.025):
            return False
    return all(holds(positions[a],rel,positions[b]) for a,rel,b in goals)


def run_spatial(seed,selection,*,weights,world,contact,goals=None,fault=None,skill=None,runtime=False):
    from .visual_scene import SpatialPanda
    if type(selection) is not int or selection not in (0,1) or fault not in FAULTS:
        raise ValueError("invalid spatial task")
    if goals is None:
        goals = default_goals(selection)
    assign(goals,{k:[0,0] for k in KEYS})
    program = None
    if skill is None:
        from .skill_history import transfer
        skill,program = transfer()
    if skill not in ("aligned","overlap"):
        raise ValueError("unknown skill")
    if runtime:
        from .runtime import RUARuntime
        rt = RUARuntime(physics="mujoco",visual_seed=seed,spatial=True)
        env = rt.env
    else:
        env = SpatialPanda(seed)
    shifted = False
    def advance(cmd):
        nonlocal shifted
        if fault=="shift" and job.progress==2 and not shifted:
            first = job.log[0]["name"]
            site = job.log[-1]["remaining"][1][1]
            x,y = SITES[site]
            (rt if runtime else env).inject_disturbance("move_object",
                dict(obj_id=f"body_{KEYS.index(first)}",x=x,y=y))
            shifted = True
        if runtime:
            rt.step_once(DT,visual_cmd=cmd)
        else:
            env.step(cmd,DT)
    job = Rearrange(lambda:read_robot(env),advance,lambda offset:camera(env,offset,fault,job.progress),
                    weights,world,contact,0)
    job.program = program
    job.goals,job.skill,job.budget = goals,skill,1800
    r = job.run(selection)
    layout = job.log[0]["layout"] if job.log else None
    r.update(seed=seed,plan=job.log,fault=fault,completed=job.progress,goals=goals,skill=skill,
             replans=sum(bool(e.get("changed")) for e in job.log),settled=oracle(env,goals,layout))
    if runtime:
        record_task(rt,job,r,selection,fault)
        r["episode"]["events"][-1].update(goals=goals,policy=skill)
    return r


def audit_spatial(sim,check,tick,events):
    trace = Evidence(check["views"],events)
    trace.progress = 0
    if check["policy"] not in ("aligned","overlap"):
        raise ValueError("invalid skill")
    disturbances = [e for e in events if e["kind"]=="disturbance"]
    if check["success"]:
        if len(disturbances)!=int(check["fault"]=="shift"):
            raise ValueError("disturbance mismatch")
        if disturbances and (disturbances[0]["action"]!="move_object" or
                             disturbances[0]["params"]["obj_id"]!="body_1"):
            raise ValueError("invalid shift evidence")
    if check["success"] or check["reason"]=="unsupported_offset":
        reason = "verified"
        try:
            execute(trace,check["goals"],check["policy"])
        except Blocked as err:
            reason = str(err)
        except (StopIteration,IndexError) as err:
            raise ValueError("incomplete spatial evidence") from err
        if (trace.log!=check["plan"] or trace.total!=tick or next(trace.frames,None) is not None
                or check["reason"]!=reason or check["success"]!=(reason=="verified")
                or check["success"]!=oracle(sim,check["goals"],trace.log[0]["layout"])):
            raise ValueError("spatial divergence")
    actual = oracle(sim,check["goals"],check["plan"][0]["layout"]) if check["plan"] else False
    return dict(verified=check["success"],settled=actual,frames=len(check["views"]))
