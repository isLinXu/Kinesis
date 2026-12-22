"""Semantic pick-and-place with sampled visual servo corrections in simulation."""
import json
import math
from pathlib import Path

from .graph_task import GraphJob, Evidence
from .semantic import regions, ground, holds, support
from .stack_task import near, unique, same, record_task, survey
from .task_graph import LIBRARY, compose
from .visual_pick import read_robot, Blocked, DT

FAULTS = (None,"early","late","twice","blind")
POLICY = Path(__file__).resolve().parents[1]/"benchmarks/results/phase15/policy.json"


def capture(env,offset):
    return regions(env.rgbd(offset=offset),offset)


def probe(env,fault):
    return [] if fault=="blind" else capture(env,.34)


def execute(io,prompt,schedule):
    rows = io.inspect(2)
    spec = ground(prompt,rows)
    if [(r["shape"],r["level"]) for r in rows]!=[("长板",2),("圆柱",1)]:
        raise Blocked("unsupported_geometry")
    original = rows
    program = compose(json.loads(LIBRARY.read_text()))
    for i,dest in enumerate(spec["sites"]):
        target = unique(rows,original[i])
        entry = dict(task="transfer",tick=io.total,spec=spec,actions=program,checks=[],label=spec["labels"][i])
        io.log.append(entry)
        if i:
            elapsed = 0
            for sample in schedule:
                observed = io.track(target,sample-elapsed)
                elapsed = sample
                if not observed:
                    raise Blocked("vision_lost")
                current = unique(observed,target)
                if current["level"]!=1 or current["shape"]!="圆柱" or not near(current,target["xy"],.095):
                    raise Blocked("unsafe_change")
                changed = not near(current,target["xy"],.008)
                entry["checks"].append(dict(tick=io.total,xy=current["xy"],corrected=changed))
                if changed:
                    rows = [current if r==target else r for r in rows]
                    target = current
        entry.update(xy=target["xy"],dest=dest)
        if any(near(r,dest,.085) for r in rows if r!=target):
            raise Blocked("occupied")
        if not io.attempt(rows,target,dest,None,program):
            raise Blocked("lost_grip")
        rows = io.inspect(4)
        if not near(unique(rows,target),dest,.025):
            raise Blocked("missed_site")
        if not i:
            bases = [r for r in rows if not any(same(r,o) for o in original)]
            if len(bases)!=2 or any(r["level"]!=1 for r in bases):
                raise Blocked("missing_support")
            edge = support(target["polygon"],target["xy"],[b["polygon"] for b in bases])
            if not edge["stable"] or edge["contacts"]!=2:
                raise Blocked("unstable_support")
            entry["support"] = edge
    reference = rows
    for _ in range(2):
        rows = io.inspect(4)
        for r in reference:
            if not near(unique(rows,r),r["xy"],.005):
                raise Blocked("unstable_scene")
        placed = [unique(rows,r) for r in original]
        if any(not near(obj,p,.025) or obj["level"]!=1 for obj,p in zip(placed,spec["sites"])):
            raise Blocked("missed_site")
        if not all(holds(placed[a]["xy"],rel,placed[b]["xy"]) for a,rel,b in spec["goals"]):
            raise Blocked("goal_violation")
    io.log.append(dict(task="verified",tick=io.total))


class SemanticJob(GraphJob):
    def execute(self,selection):
        execute(self,self.prompt,self.schedule)

    def track(self,target,duration):
        self.move("track",[*target["xy"],.24],hold=duration)
        rows = self.look()
        self.views.append(dict(tick=self.total,tracking=True,objects=rows))
        return rows


class Trace(Evidence):
    def track(self,target,duration):
        frame = next(self.frames)
        for step in self.steps[self.total:self.total+duration]:
            if step["phase"]!="track" or step["target"]!=[*target["xy"],.24]:
                raise ValueError("invalid tracking command")
        self.total += duration
        if frame["tick"]!=self.total or not frame.get("tracking"):
            raise ValueError("missing tracking observation")
        return frame["objects"]


def oracle(env,spec):
    objs = list(env.objects.values())
    if any(o.grasped or math.hypot(*o.vel)>.025 or abs(o.pos[2]-.03)>.004 for o in objs):
        return False
    if any(math.dist(o.pos,env.model.body(o.obj_id).pos)>.01 for o in objs[:2]):
        return False
    xy = [o.pos[:2] for o in objs[2:]]
    return (all(math.dist(p,q)<.025 for p,q in zip(xy,spec["sites"])) and
            all(holds(xy[a],rel,xy[b]) for a,rel,b in spec["goals"]))


def validate(schedule):
    if (type(schedule) is not list or len(schedule)>6 or
            any(type(n) is not int or not 2<=n<=14 for n in schedule) or schedule!=sorted(set(schedule))):
        raise ValueError("invalid probe schedule")
    return schedule


def run_semantic(seed,prompt,*,weights,world,contact,fault=None,schedule=None):
    from .runtime import RUARuntime
    if fault not in FAULTS:
        raise ValueError("invalid semantic fault")
    if schedule is None:
        from .skill_evolution import promoted
        schedule = promoted(json.loads(POLICY.read_text()))
    validate(schedule)
    rt = RUARuntime(physics="mujoco",visual_seed=seed,semantic=True)
    env = rt.env
    approach = 0
    first,second = 3+seed%2,7+(seed//2)%2
    def advance(cmd):
        nonlocal approach
        if len(job.log)==2 and job.events[-1]["stage"] in ("track","approach"):
            approach += 1
            if (fault in ("early","twice") and approach==first) or (fault in ("late","twice") and approach==second):
                x = .245 if approach==first or fault=="late" else .164
                rt.inject_disturbance("move_object",dict(obj_id="body_3",x=x,y=.11))
        rt.step_once(DT,visual_cmd=cmd)
    job = SemanticJob(lambda:read_robot(env),advance,lambda offset:capture(env,offset),
                      weights,world,contact,0)
    job.look = lambda:probe(env,fault)
    job.prompt,job.schedule = prompt,schedule
    r = job.run(0)
    r.update(seed=seed,fault=fault,plan=job.log,prompt=prompt,schedule=schedule,
             settled=bool(job.log) and oracle(env,job.log[0]["spec"]),
             corrections=sum(c["corrected"] for e in job.log for c in e.get("checks",[])))
    record_task(rt,job,r,0,fault)
    r["episode"]["events"][-1].update(prompt=prompt,schedule=schedule)
    return r


def audit_semantic(env,check,tick,events):
    schedule = validate(check["schedule"])
    if check["selection"]!=0 or check["fault"] not in FAULTS:
        raise ValueError("invalid semantic task")
    trace = Trace(check["views"],events)
    if check["success"] or check["reason"]=="vision_lost":
        reason = "verified"
        try:
            execute(trace,check["prompt"],schedule)
        except Blocked as err:
            reason = str(err)
        except (StopIteration,IndexError) as err:
            raise ValueError("incomplete semantic trace") from err
        if (trace.total!=tick or trace.log!=check["plan"] or next(trace.frames,None) is not None
                or check["reason"]!=reason or check["success"]!=(reason=="verified")
                or check["success"]!=oracle(env,trace.log[0]["spec"])):
            raise ValueError("semantic divergence")
        onset = trace.log[1]["tick"]
        shifts = [e["tick"]-onset for e in events if e["kind"]=="disturbance"]
        a,b = 2+env.seed%2,6+(env.seed//2)%2
        if shifts!={None:[],"blind":[],"early":[a],"late":[b],"twice":[a,b]}.get(check["fault"]):
            raise ValueError("disturbance mismatch")
    spec = ground(check["prompt"],check["views"][0]["objects"])
    return dict(verified=check["success"],settled=oracle(env,spec),frames=len(check["views"]))
