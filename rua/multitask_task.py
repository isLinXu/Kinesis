"""Isolated full-episode imitation with physical and visual acceptance checks."""
import math
import json
import numpy as np
from .multitask import DATA, STAGES, decode, policy, COLORS
from .shape_grasp import scan
from .foundation_task import Controller
from .vla_task import observe
from .vla_geometry import clearance, reachable
from .visual_pick import Blocked, read_robot, picture, DT
from .stack_task import record_task
from .embodiment import ActionCommand


def safe_window(frames,tick,xy):
    """Forecast the simulator's harmonic obstacle from two RGB-D sphere fits."""
    seen = [f for f in frames if f["obstacle"] is not None]
    if len(seen)<2 or tick-seen[-1]["tick"]>4:
        raise Blocked("stale_obstacle")
    a,b = seen[-2:]
    w = np.array([1.4,1.1])*DT
    angle = (b["tick"]-a["tick"])*w
    if np.min(abs(np.sin(angle)))<.01:
        raise Blocked("uncertain_obstacle")
    now = np.array(b["obstacle"][:2])
    quadrature = (now*np.cos(angle)-a["obstacle"][:2])/np.sin(angle)
    t = np.arange(12,59)[:,None]+tick-b["tick"]
    path = now*np.cos(t*w)+quadrature*np.sin(t*w)
    return float(np.linalg.norm(path-xy,axis=1).min())>.18


class MultiController(Controller):
    def wait_to_return(self):
        start = self.total
        self.waiting = True
        for _ in range(130):
            if self.total-self.views[-1]["tick"]>=4:
                self.sense("carry")
            if safe_window(self.views,self.total,self.action["dest"]):
                self.waiting = False
                self.log.append(dict(task="return_window",tick=self.total,wait=self.total-start))
                return
            pos = np.array(self.read()["ee_pos"])
            goal,move,grip = policy(self.model,self.action,self.pose,"carry",True,pos)
            self.proposal = move,grip
            self.move("carry",goal.tolist(),grip,hold=1,carrying=True)
        raise Blocked("no_return_window")

    def control(self,stage,goal,robot):
        pos = np.asarray(robot["ee_pos"])
        goal = np.asarray(goal)
        move,grip = self.proposal
        if not np.isfinite(move).all() or np.linalg.norm(move)>.017001 or grip not in (-1,0,1):
            raise Blocked("invalid_action")
        if self.obstacle and clearance(pos,pos+move,self.obstacle)<.165:
            raise Blocked("unsafe_step")
        cmd = ActionCommand(*move.tolist(),gripper_cmd=grip,source="visual_multitask")
        return cmd,dict(before=pos,raw=move,predicted=move,path=[(pos+move).tolist()],
                        choice=0,changed=False,fallback=False)

    def execute(self,selection):
        self.sense("init")
        self.log.append(dict(task="pick",tick=0,action=self.action,pose=self.pose))
        for i,stage in enumerate(STAGES):
            if stage=="place" and self.timed and self.obstacle and self.action["task"]=="inspect":
                self.wait_to_return()
            hold = round(self.model["duration"][i]) if stage in ("close","release","settle") else 0
            for k in range(96):
                if hold and k==hold:
                    break
                if self.total!=self.views[-1]["tick"] and (not k or stage=="carry" and k==1
                                                          or self.total-self.views[-1]["tick"]>=4):
                    self.sense(stage)
                pos = np.array(self.read()["ee_pos"])
                raised = self.obstacle is not None
                goal,move,grip = policy(self.model,self.action,self.pose,stage,raised,pos)
                if stage=="carry" and raised:
                    goal = np.asarray(self.trajectory(pos,goal.tolist()))
                    delta = goal-pos
                    move = delta*min(self.model["gain"][i],.014/max(1e-10,np.linalg.norm(delta)))
                if not hold and k>=2 and np.linalg.norm(goal-pos)<.006:
                    break
                self.proposal = move,grip
                self.move(stage,goal.tolist(),grip,hold=1,carrying=stage in ("lift","carry","place"))
            else:
                raise Blocked("unreachable")
            if stage=="approach" and self.total-self.last_seen>12:
                raise Blocked("stale_target")
            if stage=="close" and not self.read()["held_object"]:
                raise Blocked("no_contact")
            if stage=="release" and self.read()["held_object"]:
                raise Blocked("release_failed")
        self.sense("final")
        for f in self.views[-3:]:
            if not any(o["color"]==self.action["color"] and math.dist(o["xy"],self.action["dest"])<.022
                       for o in f["objects"]):
                raise Blocked("placement_unverified")
        self.log.append(dict(task="verified",tick=self.total))


def setup(env,prompt):
    model = json.loads((DATA/"actor.json").read_text())
    rows = scan(env)
    spec = decode(model,prompt,rows)
    pose = rows[spec["index"]]["pose"]
    reachable(pose)
    return model,rows,spec,pose


def run(seed,prompt,fault=None,*,side=True,timed=True):
    from .runtime import RUARuntime
    if fault not in (None,"blind","obstacle"):
        raise ValueError("unknown fault")
    rt = RUARuntime(physics="mujoco",visual_seed=seed,multitask=True)
    env = rt.env
    model,rows,action,pose = setup(env,prompt)
    target = action["color"]
    def camera(tick,x):
        if not tick:
            return dict(tick=0,offset=0.,objects=rows,obstacle=None)
        frame = observe(env,tick,fault,x)
        if getattr(job,"waiting",False) and not frame.get("blind") and frame["obstacle"] is None:
            for offset in (-.32,.32):
                extra = observe(env,tick,fault,offset)
                if extra["obstacle"] is not None:
                    frame = extra
                    break
        if not frame.get("blind") and (tick<=24 or job.events[-1]["stage"]=="settle"):
            frame["objects"] = scan(env,target,localize=tick>24)
            if tick<=24 and frame["objects"]:
                # Reject cropped surfaces that can rotate the apparent jaw by 90 degrees.
                candidate = frame["objects"][0]["pose"]
                if (candidate["points"]<.58*pose["points"] or
                        abs(np.array(candidate["rotation"])[:,1]@np.array(pose["rotation"])[:,1])<.85):
                    frame["objects"] = []
            if side and tick<=24 and not frame["objects"]:
                # An occluded grasp need not be re-fit when a side camera independently
                # confirms that its top surface has not moved.
                seen = scan(env,target,localize=True)
                if seen and math.dist(seen[0]["xy"],job.pose["tcp"][:2])<.010:
                    frame["objects"] = seen
                    frame["side_confirmation"] = True
        return frame

    from scipy.spatial.transform import Rotation, Slerp
    closest,spawned = 1.,False
    transport = None
    carry_start = 0
    def advance(cmd):
        nonlocal closest,spawned,transport,carry_start
        cmd.rotation = job.pose["rotation"]
        if job.events[-1]["stage"]=="carry" and transport is None and action["task"]!="inspect":
            carry_start = job.total
            # Level the object gradually before approaching a horizontal bin.
            neutral = [[0,1,0],[1,0,0],[0,0,-1]]
            transport = Slerp([0,28],Rotation.from_matrix([cmd.rotation,neutral]))
        if transport is not None:
            cmd.rotation = transport(min(28,job.total-carry_start)).as_matrix().round(8).tolist()
        if fault=="obstacle" and job.events[-1]["stage"]=="carry" and not spawned:
            rt.inject_disturbance("spawn_obstacle",dict(x=0.,y=0.,z=.128,oscillate=True))
            spawned = True
        rt.step_once(DT,visual_cmd=cmd)
        closest = min(closest,env.min_obstacle_clearance)

    job = MultiController(lambda:read_robot(env),advance,camera,"imitation")
    job.timed = timed
    job.model,job.pose,job.action = model,pose,action
    job.obstacle,job.raised,job.last_seen = None,False,0
    job.periodic,job.prompt,job.skill,job.log = False,prompt,dict(period=4,overpass=.38),[]
    r = job.run(0)
    # IDs are used only by this post-run oracle.
    idx = (COLORS.index(target)-seed)%4
    settled = True
    for i,o in enumerate(env.objects.values()):
        dest = [*action["dest"],.03] if i==idx and action["task"]!="inspect" else env.model.body(o.obj_id).pos
        if math.dist(o.pos,dest)>(.022 if i==idx else .01) or math.hypot(*o.vel)>.025 or o.grasped:
            settled = False
    steps = [e for e in rt.episode.events if e["kind"]=="step"]
    lifted = [e["state"] for e,s in zip(steps,job.events) if s["stage"] in ("lift","carry","place")]
    held = bool(lifted) and all(s["held"]==f"body_{idx}" for s in lifted) and max(
        s["objects"][f"body_{idx}"][2] for s in lifted)>.17
    if r["success"] and not (settled and held):
        r.update(success=False,reason="physical_verification")
    r.update(seed=seed,fault=fault,prompt=prompt,plan=job.log,selection=action["index"],settled=settled,
             lifted=held,clearance=closest,family=env.objects[f"body_{idx}"].family)
    record_task(rt,job,r,r["selection"],fault)
    for e in steps:
        e["skill"] = "multitask_grasp"
        e["world"]["prediction"]["model"] = "multitask"
    r["episode"]["events"][-1].update(prompt=prompt,lifted=held,settled=settled)
    if timed and fault=="obstacle" and action["task"]=="inspect":
        r["episode"]["events"][-1]["timed"] = True
    if side:
        r["episode"]["events"][-1]["side_confirmation"] = True
    return r


def experiment(seed,payload):
    from .visual_scene import MultiPanda
    text = payload.get("prompt")
    try:
        if payload.get("action")=="preview":
            env = MultiPanda(seed)
            _,rows,action,_ = setup(env,text)
            return dict(image=picture(env.rgbd()[0]),objects=rows,spec=action,motion_authorized=False)
        if payload.get("action")=="run":
            return run(seed,text,payload.get("fault"))
    except Blocked as exc:
        raise ValueError(str(exc)) from exc
    raise ValueError("invalid multitask request")


def audit(data):
    events = data["events"]
    if not events or events[-1].get("kind")!="visual_result":
        raise ValueError("missing multitask result")
    check = events[-1]
    try:
        result = run(data["visual_seed"],check["prompt"],check["fault"],side=check.get("side_confirmation",False),timed=check.get("timed",False))
    except Blocked as exc:
        raise ValueError("invalid scene") from exc
    from .foundation_task import compare_trace
    compare_trace(data,result)
    return dict(verified=result["success"],settled=result["settled"],frames=len(result["views"]))
