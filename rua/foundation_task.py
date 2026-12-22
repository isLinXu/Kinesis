"""Simulation-only vision-language policy with a learned Cartesian actor."""
import json
import numpy as np
from .embodiment import ActionCommand
from .foundation import score
from .pixel_actor import features, predict
from .offline_policy import act, DATA
from .reconstruction import scan
from .stack_task import record_task
from .visual_pick import Blocked, DT, picture, read_robot
from .vla_task import Servo, choose, observe, oracle, validate
from .vla_geometry import clearance


def decide(prompt,rows,scores):
    action = choose(prompt,rows)
    if not isinstance(scores,list) or any(type(x) not in (int,float) for x in scores):
        raise ValueError("invalid model scores")
    p = np.asarray(scores,float)
    if (p.shape!=(5,) or not np.isfinite(p).all() or min(p)<0 or abs(sum(p)-1)>1e-5
            or p.max()<.55 or p.argmax()!=2*action["index"]+action["site"]):
        raise ValueError("模型不确定或与场景指令不一致")
    return dict(**action,vl=scores)


def optimize(start,end,center,velocity):
    """Receding-horizon cubic splines. Test swept segments in the moving frame."""
    a,b,c,v = map(np.asarray,(start,end,center,velocity))
    t = np.linspace(0,1,25)[:,None]
    duration = max(1.,np.linalg.norm(b-a)/.012)
    obstacle = c+v*np.minimum(8,t*duration)
    best = None
    for rise in (0.,.5,1.):
        for bow in (0.,.07,-.07,.14,-.14):
            p = a+(b-a)*(1-rise)/3+[0,bow,(b[2]-a[2])*rise]
            q = b-(b-a)/3+[0,bow,(b[2]-a[2])*rise/3]
            path = (1-t)**3*a+3*t*(1-t)**2*p+3*t*t*(1-t)*q+t**3*b
            relative = path-obstacle
            gap = min(clearance(x,y,[0,0,0]) for x,y in zip(relative,relative[1:]))
            if gap<.18 or np.max(abs(path[:,1]))>.27:
                continue
            cost = np.linalg.norm(np.diff(path,axis=0),axis=1).sum()+10*np.square(
                np.diff(path,2,axis=0)).sum()+.0003/(gap-.17)
            if best is None or cost<best[0]:
                best = cost,path,gap
    if best is None:
        raise Blocked("route_blocked")
    _,path,gap = best
    index = next((i for i,x in enumerate(path) if np.linalg.norm(x-a)>.04),24)
    return path[index].tolist(),gap


class Controller(Servo):
    def resolve(self,prompt,rows):
        return decide(prompt,rows,self.scores)

    def trajectory(self,pos,goal):
        if self.obstacle is None:
            return goal
        if not self.skill["overpass"]:
            raise Blocked("route_blocked")
        if not self.raised:
            self.log.append(dict(task="overpass",tick=self.total,center=self.obstacle))
            self.raised = True
        goal[2] = self.skill["overpass"]
        frames = [f for f in self.views if f["obstacle"]]
        last = frames[-1]
        v = np.zeros(3)
        if len(frames)>1:
            prev = frames[-2]
            v = np.subtract(self.obstacle,prev["obstacle"])/(last["tick"]-prev["tick"])
        center = np.asarray(self.obstacle)+v*(self.total-last["tick"])
        target,gap = optimize(pos,goal,center,v)
        self.log.append(dict(task="spline",tick=self.total,gap=round(gap,5),goal=target))
        return target

    def control(self,stage,goal,robot):
        pos = np.asarray(robot["ee_pos"])
        move,grip = act(self.policy,stage,goal,pos)
        direct = stage=="approach" and self.pixel is not None
        fallback = False
        if direct:
            proposal = predict(self.pixel,self.features,self.prompt,pos)
            error = float(np.linalg.norm(proposal-move))
            if not np.isfinite(error):
                raise Blocked("invalid_action")
            fallback = error>.002
            if not fallback:
                move = proposal
            self.log.append(dict(task="attention",tick=self.total,error_mm=round(error*1000,4),
                                 accepted=not fallback))
        if self.obstacle and clearance(pos,pos+move,self.obstacle)<.165:
            raise Blocked("unsafe_step")
        cmd = ActionCommand(*move.tolist(),gripper_cmd=grip,source="visual_attention" if direct and not fallback else "visual_imitation")
        return cmd,dict(before=pos,raw=move,predicted=move,path=[(pos+move).tolist()],
                        choice=0,changed=False,fallback=fallback)


def run(seed,prompt,fault=None,evidence=None,*,pixel=True):
    from .runtime import RUARuntime
    if fault not in (None,"obstacle","blind"):
        raise ValueError("unsupported fault")
    rt = RUARuntime(physics="mujoco",visual_seed=seed,foundation=True)
    env = rt.env
    initial = scan(env)
    colors = [r["color"] for r in initial]
    if evidence is None:
        scores = score(env.rgbd()[0],prompt,initial)
    elif (seed,prompt,colors)==(evidence["seed"],evidence["prompt"],evidence["colors"]):
        scores = evidence["scores"]
    else:
        raise ValueError("wrong scene evidence")
    def camera(tick,offset):
        if not tick:
            return dict(tick=0,offset=0.,objects=initial,obstacle=None)
        frame = observe(env,tick,fault,offset)
        if not frame.get("blind") and tick<=24:
            try:
                frame["objects"] = scan(env)
            except Blocked:
                frame["objects"] = []
        return frame

    closest,spawned = 1.,False
    def advance(cmd):
        nonlocal closest,spawned
        cmd.rotation = job.pose["rotation"]
        if fault=="obstacle" and job.events[-1]["stage"]=="carry" and not spawned:
            rt.inject_disturbance("spawn_obstacle",dict(x=0.,y=0.,z=.128,oscillate=True))
            spawned = True
        rt.step_once(DT,visual_cmd=cmd)
        closest = min(closest,env.min_obstacle_clearance)

    job = Controller(lambda:read_robot(env),advance,camera,"imitation")
    job.policy = json.loads((DATA/"policy.json").read_text())
    job.action,job.obstacle,job.raised,job.last_seen = None,None,False,0
    job.periodic,job.prompt,job.skill,job.log = False,prompt,validate(job.policy["skill"]),[]
    job.pixel = json.loads((DATA/"pixel.json").read_text()) if pixel else None
    job.features = features(env.rgbd()) if pixel else None
    job.scores = scores
    r = job.run(0)
    r.update(seed=seed,prompt=prompt,fault=fault,skill=job.skill,plan=job.log,clearance=closest,
             settled=oracle(env,job.action),selection=job.action["index"])
    record_task(rt,job,r,r["selection"],fault)
    for e in r["episode"]["events"]:
        if e["kind"]=="step":
            e["skill"] = "foundation_grasp"
            e["world"]["prediction"]["model"] = "imitation"
    r["episode"]["events"][-1].update(prompt=prompt,scores=scores,colors=colors,policy=job.skill)
    if pixel:
        r["episode"]["events"][-1]["actor"] = "attention"
    return r


def experiment(seed,payload):
    prompt = payload.get("prompt")
    if payload.get("action")=="preview":
        from .visual_scene import FoundationPanda
        env = FoundationPanda(seed)
        rows = scan(env)
        rgb = env.rgbd()[0]
        spec = decide(prompt,rows,score(rgb,prompt,rows))
        return dict(objects=rows,image=picture(rgb),spec=spec,motion_authorized=False)
    if payload.get("action")!="run":
        raise ValueError("invalid foundation action")
    return run(seed,prompt,payload.get("fault"))


def audit(data):
    """Regenerate vision, spline, policy and physics. Logits are evidence, not recomputed."""
    events = data["events"]
    if not events or not isinstance(events[-1],dict) or events[-1].get("kind")!="visual_result":
        raise ValueError("missing visual result")
    check = events[-1]
    seed = data["visual_seed"]
    evidence = dict(seed=seed,prompt=check["prompt"],colors=check["colors"],scores=check["scores"])
    try:
        result = run(seed,check["prompt"],check["fault"],evidence,pixel="actor" in check)
    except Blocked as exc:
        raise ValueError("invalid initial scene") from exc
    compare_trace(data,result)
    if result["success"] and not result["settled"]:
        raise ValueError("unconfirmed placement")
    return dict(verified=result["success"],settled=result["settled"],frames=len(result["views"]))


def compare_trace(data,result):
    events = data["events"]
    expected = json.loads(json.dumps(result["episode"],allow_nan=False))
    if data["ticks"]!=result["steps"] or len(events)!=expected["count"]:
        raise ValueError("incomplete policy trace")
    def canonical(event):
        row = {k:v for k,v in event.items() if k!="at"}
        if "world" in row:
            row["world"] = {k:v for k,v in row["world"].items() if k!="captured_at"}
        return row
    for a,b in zip(events,expected["events"]):
        if canonical(a)!=canonical(b):
            raise ValueError(f"policy divergence at {b['tick']}")
