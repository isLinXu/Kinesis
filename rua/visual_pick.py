"""Visual pick from anonymous RGB-D proposals in an isolated Panda simulation."""
from functools import lru_cache
import math

import numpy as np

from .config import JEPAConfig
from .embodiment import ActionCommand
from .instances import detect
from .table_tracks import TableTracks
from .horizon import shoot
from .active_views import choose_camera, fuse
from .object_world import Belief
from .jepa import ActionConditionedJEPA

HOME = [0., -.02, .30]
DEST = [.33, -.11]
DT = .04


@lru_cache(maxsize=1)
def predictor():
    # Frozen and independent of the runtime's privileged training stream.
    return ActionConditionedJEPA(JEPAConfig())


def proposals(image, support=False):
    frame = detect(*image, 0.)
    rows = []
    for obj in frame["instances"]:
        x,y,z = obj["surface_xyz"]
        height = obj["height_m"]
        width = max(obj["top_size"])
        if (.036 < height < .105 and abs(z+height-1) < .006
                and .03 <= width <= .078 and obj["fill"] > .48):
            rows.append(dict(xy=[x,-y], rgb=obj["rgb"], height=height, width=round(width,5),
                             bbox=obj["bbox"]))
            if support:
                rows[-1]["support"] = obj["top_pixels"]
    return sorted(rows, key=lambda r:r["xy"][0])


def match(rows, target):
    near = [r for r in rows if math.dist(r["rgb"],target["rgb"]) < 42
            and abs(r["height"]-target["height"]) < .007]
    return near[0] if len(near)==1 else None


def plan(robot, goal, grip, mode, weights):
    """Rank bounded translations with a latent one-step prediction and learned residual."""
    net = predictor()
    pos = np.asarray(robot["ee_pos"])
    diff = np.asarray(goal)-pos
    distance = np.linalg.norm(diff)
    direction = diff/max(distance,1e-9)
    limit = .014 if robot["held_object"] else .017
    nominal = min(distance*.65,limit)
    moves = np.minimum(nominal*np.array([.6,1.,1.35]),limit)[:,None]*direction
    # Evaluate a bounded feed-forward correction for the measured arm velocity.
    compensated = moves[-1] - .25*np.array(robot["ee_vel"])*DT
    compensated *= min(1.,limit/max(np.linalg.norm(compensated),1e-9))
    if mode != "collect":
        moves = np.vstack([moves,compensated])
    inputs = np.column_stack([moves,[grip]*len(moves)])
    latent = net.encode_context(net.state_vector_from_obs(dict(robot=robot,objects={})))
    # Subtract predicted drift at identical finger motion to isolate arm response.
    future,_ = net.predict_next(latent, np.vstack([inputs,[0.,0.,0.,grip]]))
    pred = (future[:-1]-future[-1]) @ net.W_probe.T
    features = np.column_stack([pred, moves, np.tile(np.array(robot["ee_vel"])*DT,(len(moves),1))])
    raw = pred.copy()
    if weights is not None:
        pred = pred + features @ weights
    cost = np.linalg.norm(diff-pred,axis=1) + .12*np.linalg.norm(moves,axis=1)
    # A wildly inaccurate prediction cannot expand the controller's action envelope.
    valid = np.isfinite(cost).all() and np.linalg.norm(pred-moves,axis=1).max() < .012
    index = int(cost.argmin()) if mode!="servo" and valid and distance>.001 else 1
    return (ActionCommand(*moves[index].tolist(),gripper_cmd=grip,source="visual_"+mode),
            dict(features=features[index], before=pos, raw=raw[index], predicted=pred[index], costs=cost.round(6).tolist(),
                 choice=index, changed=bool(np.linalg.norm(moves[index]-moves[1])>1e-6), fallback=not valid))


class Blocked(Exception):
    pass


class VisualPick:
    """Consumes only RGB-D, TCP, velocity, opening and aggregate tactile evidence."""
    def __init__(self, read, advance, camera, mode="jepa", weights=None, clutter=False, world=None, dense=False, contact=None):
        self.multiview = True
        self.world = world
        self.belief = None
        self.count = 6 if dense else 4 if clutter else 2
        self.contact = contact
        self.choice = None
        self.retry = None
        self.tracks = None
        self.read, self.advance, self.camera = read, advance, camera
        self.mode, self.weights = mode, weights
        self.samples = []
        self.events = []
        self.views = []
        self.total = 0
        self.budget = 360
        self.periodic = True
        self.relocks = 0

    def scan(self):
        if self.views and self.views[-1]["tick"]==self.total:
            return self.views[-1]["objects"]
        rows = proposals(self.camera(), self.count>=4)
        frame = dict(tick=self.total, objects=rows)
        if self.belief is not None and self.multiview:
            offset = choose_camera(rows,self.tracks,self.read()["ee_pos"])
            if offset is not None:
                side = proposals(self.camera(offset),True)
                rows,count = fuse(rows,side,offset,self.tracks.templates)
                frame.update(objects=rows,offset=offset,side=side,recovered=count)
        self.views.append(frame)
        if self.tracks:
            stage = frame["stage"] = self.events[-1]["stage"]
            attached = self.read()["ee_pos"][:2] if stage in ("lift","carry","place") else (
                DEST if stage in ("release","retreat","clear_view","verify") else None)
            frame["tracks"] = self.tracks.update(self.total,rows,attached)
            if self.belief is not None:
                self.belief.observe(self.tracks)
            moved = {i for i in self.tracks.visible if i!=self.tracks.selected and
                     math.dist(self.tracks.last[i]["xy"],self.tracks.templates[i]["xy"])>.012}
            if moved & self.tracks.suspect:
                raise Blocked("neighbor_changed")
            self.tracks.suspect = moved
        return rows

    def move(self, stage, xyz, grip=0., *, hold=0, carrying=False, watch=None):
        self.events.append(dict(stage=stage,tick=self.total,goal=list(xyz)))
        for i in range(85):
            robot = self.read()
            if carrying and not robot["held_object"]:
                raise Blocked("lost_grip")
            if self.total >= self.budget:
                raise Blocked("step_budget")
            if self.periodic and self.tracks and self.total%8==0 and stage!="verify":
                self.scan()
                if watch is not None and self.tracks.selected in self.tracks.visible:
                    if math.dist(self.tracks.last[self.tracks.selected]["xy"],watch["xy"])>.006:
                        return "recheck"
            if watch is not None and i==4:
                current = match(self.scan(),watch)
                if current is None or math.dist(current["xy"],watch["xy"])>.006:
                    return "recheck"
            if hold and i>=hold:
                return
            if not hold and math.dist(robot["ee_pos"],xyz)<.006 and i>=2:
                return
            if self.mode=="imitation":
                cmd,row = self.control(stage,xyz,robot)
            elif self.mode in ("mpc","risk","contact"):
                if self.belief is not None:
                    self.belief.sync(robot)
                interaction = self.contact if stage=="lift" else None
                if interaction and self.choice is None:
                    self.choice = interaction.choose(robot)
                proposal = shoot(predictor(),robot,xyz,grip,self.weights,
                                 self.tracks.neighbors() if self.tracks else (),belief=self.belief,
                                 contact=interaction,lift_limit=(self.retry or self.choice)["limit"] if interaction else None)
                if proposal is None:
                    raise Blocked("unsafe_horizon")
                cmd,row = proposal
            else:
                cmd, row = plan(robot,xyz,grip,self.mode,self.weights)
            row.update(robot=robot,action=[cmd.dx,cmd.dy,cmd.dz,grip])
            self.advance(cmd)
            row["action"][3] = cmd.gripper_cmd
            if self.belief is not None:
                self.belief.advance(row)
            self.total += 1
            after = self.read()
            row["actual"] = np.asarray(after["ee_pos"])-row["before"]
            self.samples.append(row)
            if after["collision_warning"]:
                raise Blocked("collision")
        raise Blocked("unreachable")

    def execute(self, selection):
        if type(selection) is not int or selection not in range(self.count):
            raise ValueError("Select a visible instance")
        first = self.scan()
        if len(first)!=self.count:
            raise Blocked("missing_instance")
        target = first[selection]
        if self.count>=4:
            self.tracks = TableTracks(first,selection)
            self.views[0]["tracks"] = self.tracks.snapshot(0)
            if self.mode in ("risk","contact"):
                self.belief = Belief(self.world,self.tracks)
        self.move("confirm",HOME,hold=3)
        second = match(self.scan(),target)
        if not second:
            raise Blocked("ambiguous_target")
        shift = math.dist(target["xy"],second["xy"])
        if shift>.045:
            raise Blocked("moved_too_far")
        if shift>.006:
            self.relocks += 1
            self.move("reacquire",HOME,hold=3)
            fresh = match(self.scan(),second)
            if not fresh or math.dist(second["xy"],fresh["xy"])>.004:
                raise Blocked("unstable_target")
            second = fresh
        xy = second["xy"]
        if not (.09 < abs(xy[0]) < .27 and (.018 if self.count==6 else .035) < xy[1] < .185):
            raise Blocked("outside_pick_region")
        z = max(.049,second["height"]*.63)
        # Re-observe during approach. If position changed or the hand occluded it,
        # withdraw before acquiring another pair. No blind descent on stale pixels.
        if self.move("approach",[*xy,.23],watch=second)=="recheck":
            stand_off = (self.tracks.explore(self.total,self.read()["ee_pos"])
                         if self.tracks else [0., -.125, .245])
            self.move("withdraw",stand_off)
            current = match(self.scan(),second)
            if not current or math.dist(current["xy"],second["xy"])>.045:
                raise Blocked("approach_lost")
            self.move("reacquire",stand_off,hold=3)
            fresh = match(self.scan(),current)
            if not fresh or math.dist(current["xy"],fresh["xy"])>.004:
                raise Blocked("unstable_target")
            xy = fresh["xy"]
            if not (.09 < abs(xy[0]) < .27 and (.018 if self.count==6 else .035) < xy[1] < .185):
                raise Blocked("outside_pick_region")
            self.relocks += 1
            if self.move("approach",[*xy,.23],watch=fresh)=="recheck":
                raise Blocked("approach_lost")
        if self.belief is not None:
            self.belief.confirmed = np.array(xy)
        self.move("lower",[*xy,z])
        self.move("close",[*xy,z],-1.,hold=9)
        if not self.read()["held_object"]:
            raise Blocked("no_contact")
        try:
            self.move("lift",[*xy,.24],carrying=True)
        except Blocked as error:
            # Only a loss just above the table permits a single observed regrasp.
            robot = self.read()
            if (str(error)!="lost_grip" or not self.choice or robot["ee_pos"][2]>z+.018
                    or robot["collision_warning"] or self.total>130):
                raise
            self.retry = self.contact.alternative(self.choice)
            if self.retry is None:
                raise
            self.move("reopen",robot["ee_pos"],1.,hold=10)
            if self.read()["held_object"]:
                raise Blocked("release_failed")
            self.move("withdraw",[*xy,.23])
            self.move("clear_view",HOME)
            for _ in range(2):
                self.move("reacquire",HOME,hold=3)
                now = self.scan()
                current = match(now,target)
                if not current or math.dist(current["xy"],xy)>.006:
                    raise Blocked("unstable_target")
                for j,neighbor in enumerate(first):
                    if j!=selection:
                        other = match(now,neighbor)
                        if not other or math.dist(other["xy"],neighbor["xy"])>.012:
                            raise Blocked("neighbor_changed")
                xy = current["xy"]
            if self.move("approach",[*xy,.23],watch=current)=="recheck":
                raise Blocked("approach_lost")
            self.belief.confirmed = np.array(xy)
            self.move("lower",[*xy,z])
            self.move("close",[*xy,z],-1.,hold=9)
            if not self.read()["held_object"]:
                raise Blocked("no_contact")
            self.move("lift",[*xy,.24],carrying=True)
        self.move("carry",[*DEST,.24],carrying=True)
        self.move("place",[*DEST,z+.012],carrying=True)
        self.move("release",[*DEST,z+.012],1.,hold=10)
        if self.read()["held_object"]:
            raise Blocked("release_failed")
        self.move("retreat",[*DEST,.23])
        self.move("clear_view",HOME)
        observed = []
        for _ in range(3):
            self.move("verify",HOME,hold=3)
            now = self.scan()
            obj = match(now,target)
            if not obj or math.dist(obj["xy"],DEST)>.035:
                raise Blocked("placement_unverified")
            for i,neighbor in enumerate(first):
                if i!=selection:
                    other = match(now,neighbor)
                    if not other or math.dist(other["xy"],neighbor["xy"])>.012:
                        raise Blocked("neighbor_changed")
            observed.append(obj["xy"])
        if max(math.dist(p,observed[0]) for p in observed)>.004:
            raise Blocked("still_moving")

    def run(self, selection):
        try:
            self.execute(selection)
            reason = "verified"
        except Blocked as e:
            reason = str(e)
        samples = self.samples
        return dict(retry=self.retry,lift_choice=self.choice,side_views=sum("side" in f for f in self.views),
                    side_recoveries=sum(f.get("recovered",0) for f in self.views),
                    risk_changes=sum(s.get("risk",{}).get("changed",False) for s in samples),
                    explorations=self.tracks.explorations if self.tracks else [],
                    recovered=self.tracks.recovered if self.tracks else 0,
                    success=reason=="verified",reason=reason,steps=self.total,views=self.views,
                    relocks=self.relocks,stages=self.events,mode=self.mode,selection=selection,
                    compensated=sum(s["choice"]==3 for s in samples),
                    changed=sum(int(s["changed"]) for s in samples),
                    fallback=sum(int(s["fallback"]) for s in samples),motion_authorized=False,
                    **{k+"_mm":round(1000*math.sqrt(sum(float(np.sum((s[k]-s["actual"])**2))
                          for s in samples)/max(1,len(samples))),4) for k in ("raw","predicted")})


def read_robot(env):
    return dict(pads=env.pad_loads,ee_pos=list(env.ee_pos),ee_vel=list(env.ee_vel),gripper=env.gripper,
                grip_force=env.grip_force,held_object=bool(env.held_object_id),
                collision_warning=env.collision_warning)


def run_scene(seed, selection=0, *, mode="jepa", weights=None, runtime=False, fault=None, clutter=False, world=None, evaluate=False, multiview=True,
              dense=False,contact=None):
    if mode=="contact" and (contact is None or not dense):
        raise ValueError("Expected dense contact simulation and checkpoint")
    clutter = clutter or dense
    if runtime and not multiview:
        raise ValueError("Camera ablation only available in offline evaluation")
    if mode in ("risk","contact") and (world is None or not clutter or weights is None):
        raise ValueError("Risk MPC requires four tracks and both checkpoints")
    from .visual_scene import VisualPanda, ClutterPanda, DensePanda
    if runtime:
        from .runtime import RUARuntime
        from .config import RUAConfig
        rt = RUARuntime(RUAConfig(), physics="mujoco", visual_seed=seed,clutter=clutter,dense=dense)
        env = rt.env
    else:
        env = (DensePanda if dense else ClutterPanda if clutter else VisualPanda)(seed)
    if mode not in ("servo","jepa","collect","mpc","risk","contact") or fault not in (None,"shift","late_shift","jump","hide","slip","blind_end","neighbor","primary_loss","early_open"):
        raise ValueError("Unsupported test")
    if fault=="early_open" and not dense:
        raise ValueError("Use the six-body layout for a grip interruption")
    triggered = False
    truth = []
    def advance(cmd):
        nonlocal triggered
        if fault=="early_open" and job.retry is not None:
            triggered = True
        if not triggered:
            if (fault in ("shift","jump") and job.total == 1) or (fault=="late_shift" and job.total==5):
                oid = f"body_{selection}"
                params = dict(obj_id=oid,x=env.objects[oid].pos[0],y=env.objects[oid].pos[1]-
                              (.065 if fault=="jump" else .018))
                (rt if runtime else env).inject_disturbance("move_object",params)
                triggered = True
            if fault=="neighbor" and job.total==1:
                oid = f"body_{(selection+1)%len(env.objects)}"
                params = dict(obj_id=oid,x=env.objects[oid].pos[0],y=env.objects[oid].pos[1]-.022)
                (rt if runtime else env).inject_disturbance("move_object",params)
                triggered = True
            if fault=="early_open" and job.events[-1]["stage"]=="lift":
                # A recorded actuator interruption at takeoff, never a teleported object.
                cmd.gripper_cmd = 1.
                cmd.source = "sim_grip_interruption"
                if job.total-job.events[-1]["tick"]>=3:
                    triggered = True
            if fault=="slip" and env.held_object_id and env.ee_pos[2]>.135:
                (rt if runtime else env).inject_disturbance("force_slip",{})
                triggered = True
        if runtime:
            rt.step_once(DT,visual_cmd=cmd)
        else:
            env.step(cmd,DT)
        if evaluate:
            truth.append([o.pos[:] for o in env.objects.values()])
    def camera(offset=0.):
        bgr, depth, k = env.rgbd(offset=offset)
        if fault=="primary_loss" and not offset and job.total==7:
            depth.fill(0.)
        if fault=="hide" or (fault=="blind_end" and job.total>100):
            depth.fill(0.)
        return bgr, depth, k
    job = VisualPick(lambda:read_robot(env),advance,camera,mode,weights,clutter,world,dense,contact if mode=="contact" else None)
    job.multiview = multiview
    result = job.run(selection)
    # Independent oracle exclusively for offline evaluation after the controller finishes.
    obj = env.objects[f"body_{selection}"]
    error = math.dist(obj.pos[:2],DEST)
    result.update(seed=seed,fault=fault,actual_mm=round(error*1000,2),
                  settled=error<.035 and not obj.grasped and abs(obj.pos[2]-obj.height/2)<.005
                  and math.hypot(*obj.vel)<.025)
    if evaluate and mode in ("risk","contact"):
        for row,actual in zip(job.samples,truth):
            row["truth"] = actual
    if runtime:
        for event, sample in zip((e for e in rt.episode.events if e["kind"]=="step"), job.samples):
            phase = next(p for p in reversed(job.events) if p["tick"]<=event["tick"])
            if dense:
                event["pads"] = sample["robot"]["pads"]
            event.update(skill="visual_pick", phase=phase["stage"], target=phase["goal"])
            event["world"]["prediction"] = dict(model="jepa_residual" if weights is not None else "jepa_delta",
                ee=(sample["before"]+sample["predicted"]).tolist(), choice=sample["choice"],
                costs=sample["costs"], fallback=sample["fallback"])
            if "path" in sample:
                event["world"]["prediction"].update(model="mpc",path=sample["path"])
            if "objects" in sample:
                event["world"]["prediction"].update(model="risk",objects=sample["objects"],risk=sample["risk"])
            if "interaction" in sample:
                event["world"]["prediction"].update(model="contact",interaction=sample["interaction"])
        rt.episode.record("visual_result", retry=job.retry,lift_choice=job.choice,policy=mode, explorations=result["explorations"], selection=selection, success=result["success"],
                          detail=result["reason"],status="PASS" if result["success"] else "FAIL",
                          reason=result["reason"], fault=fault, views=result["views"])
        result["episode"] = rt.episode.export()
        result["after"] = None if fault in ("hide","blind_end") else picture(env.rgbd()[0])
    return result,job.samples


def picture(bgr):
    from base64 import b64encode
    import cv2
    ok, data = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Invalid simulation image")
    return "data:image/png;base64," + b64encode(data).decode("ascii")


def select_label(rows,prompt):
    """Require detector support. Check requested hue against the measured pixels."""
    import colorsys
    import re
    hues = {"red":0,"yellow":60,"green":135,"blue":225,"purple":285,"orange":30}
    requested = set(re.findall(r"[a-z]+",prompt.lower())).intersection(hues)
    hits = []
    for i,row in enumerate(rows):
        if "label" not in row:
            continue
        if requested:
            h,s,v = colorsys.rgb_to_hsv(*(x/255 for x in row["rgb"]))
            if s<.25 or v<.2 or min(abs(math.remainder(h*360-hues[c],360)) for c in requested)>30:
                row["color_conflict"] = True
                continue
        hits.append(i)
    return hits[0] if len(hits)==1 else None


def recommend(rows):
    """Select by visible clearance with a small transit cost. No object identifiers."""
    if len(rows)!=6:
        return None
    candidates = {}
    for i,r in enumerate(rows):
        gap = min(math.dist(r["xy"],q["xy"])-.5*(r["width"]+q["width"])
                  for j,q in enumerate(rows) if j!=i)
        if gap>.035:
            candidates[i] = gap-.025*math.dist(r["xy"],DEST)
    return max(candidates,key=candidates.get) if candidates else None


def preview(seed, models=None, prompt="", clutter=False, dense=False):
    from .visual_scene import VisualPanda, ClutterPanda, DensePanda
    from .instances import associate
    image = (DensePanda if dense else ClutterPanda if clutter else VisualPanda)(seed).rgbd()
    rows = proposals(image, clutter or dense)
    result = dict(seed=seed, objects=rows, image=picture(image[0]), motion_authorized=False)
    if dense and not prompt:
        result["selection"] = recommend(rows)
    if prompt:
        labels = models.detect_grounding_dino("visual_pick",image[0][:,:,::-1],prompt)
        if not labels["ok"]:
            raise ValueError("Grounding-DINO 尚未就绪，请直接点选目标")
        associate(dict(instances=rows,size=[304,192]), labels["detections"])
        result["selection"] = select_label(rows,prompt)
    return result


def experiment(payload, models, weights=None, world=None, contact=None, lift_horizon=None):
    if not isinstance(payload, dict) or type(payload.get("seed")) is not int:
        raise ValueError("Expected a simulation seed")
    seed = payload["seed"]
    if type(payload.get("stack",False)) is not bool:
        raise ValueError("Invalid stack flag")
    if type(payload.get("graph",False)) is not bool:
        raise ValueError("Invalid graph flag")
    if type(payload.get("spatial",False)) is not bool:
        raise ValueError("Invalid spatial flag")
    if type(payload.get("semantic",False)) is not bool:
        raise ValueError("Invalid semantic flag")
    if type(payload.get("vla",False)) is not bool:
        raise ValueError("Invalid VLA flag")
    if type(payload.get("consensus",False)) is not bool:
        raise ValueError("invalid consensus flag")
    if payload.get("consensus"):
        from .consensus_task import experiment as consensus_trial
        return consensus_trial(seed,payload)
    if type(payload.get("shift",False)) is not bool:
        raise ValueError("invalid shift flag")
    if payload.get("shift"):
        from .shift_task import experiment as shift_trial
        return shift_trial(seed,payload)
    if type(payload.get("detail",False)) is not bool:
        raise ValueError("invalid detail flag")
    if payload.get("detail"):
        from .detail_task import experiment as detail_trial
        return detail_trial(seed,payload)
    if type(payload.get("aligned",False)) is not bool:
        raise ValueError("invalid aligned flag")
    if payload.get("aligned"):
        from .aligned_task import experiment as aligned_trial
        return aligned_trial(seed,payload)
    if type(payload.get("unified",False)) is not bool:
        raise ValueError("invalid unified flag")
    if payload.get("unified"):
        from .transfer_task import experiment as transfer_trial
        return transfer_trial(seed,payload)
    if type(payload.get("volume",False)) is not bool:
        raise ValueError("invalid volume flag")
    if payload.get("volume"):
        from .volume_task import experiment as volume_trial
        return volume_trial(seed,payload)
    if type(payload.get("direct",False)) is not bool:
        raise ValueError("invalid direct flag")
    if payload.get("direct"):
        from .goal_session import GoalSession
        from .interaction import experiment as sequence_trial
        from functools import partial
        return sequence_trial(seed,payload,partial(GoalSession,masks=payload.get("masks")))
    if type(payload.get("sequence",False)) is not bool:
        raise ValueError("invalid sequence flag")
    if payload.get("sequence"):
        from .interaction import experiment as sequence_trial
        return sequence_trial(seed,payload)
    if type(payload.get("multitask",False)) is not bool:
        raise ValueError("invalid multitask flag")
    if payload.get("multitask"):
        from .multitask_task import experiment as multitask_trial
        return multitask_trial(seed,payload)
    if type(payload.get("foundation",False)) is not bool:
        raise ValueError("Invalid foundation flag")
    if payload.get("foundation"):
        from .foundation_task import experiment as foundation_trial
        try:
            return foundation_trial(seed,payload)
        except Blocked as exc:
            raise ValueError(str(exc)) from exc
    if payload.get("vla"):
        from .visual_scene import VLAPanda
        from .vla_geometry import perceive, reachable
        from .vla_policy import choose
        from .vla_task import run_vla
        if weights is None:
            raise ValueError("VLA 需要加载末端预测模型")
        prompt = payload.get("prompt")
        if payload.get("action")=="preview":
            image = VLAPanda(seed).rgbd()
            rows = perceive(image)["objects"]
            spec = choose(prompt,rows)
            reachable(rows[spec["index"]]["pose"])
            return dict(objects=rows,image=picture(image[0]),spec=spec,motion_authorized=False)
        if payload.get("action")!="run":
            raise ValueError("Invalid VLA request")
        return run_vla(seed,prompt,weights,fault=payload.get("fault"))
    if payload.get("semantic"):
        from .visual_scene import SemanticPanda
        from .semantic import regions, ground
        from .semantic_task import run_semantic
        if weights is None or world is None or lift_horizon is None:
            raise ValueError("语义重排需要加载末端、物体和五步接触模型")
        prompt = payload.get("prompt")
        image = SemanticPanda(seed).rgbd()
        rows = regions(image)
        spec = ground(prompt,rows)
        if payload.get("action")=="preview":
            return dict(objects=rows,image=picture(image[0]),spec=spec,motion_authorized=False)
        if payload.get("action")!="run":
            raise ValueError("Invalid semantic request")
        return run_semantic(seed,prompt,weights=weights,world=world,
                            contact=lift_horizon,fault=payload.get("fault"))
    if payload.get("spatial"):
        from .visual_scene import SpatialPanda
        from .spatial_task import run_spatial
        from .stack_task import surfaces
        if weights is None or world is None or lift_horizon is None:
            raise ValueError("空间重排需要加载末端、物体和五步接触模型")
        if payload.get("action")=="preview":
            image = SpatialPanda(seed).rgbd()
            return dict(objects=surfaces(image,graph=True),image=picture(image[0]),motion_authorized=False)
        if payload.get("action")!="run":
            raise ValueError("Invalid spatial request")
        return run_spatial(seed,payload.get("selection"),weights=weights,world=world,
                           contact=lift_horizon,goals=payload.get("goals"),fault=payload.get("fault"),runtime=True)
    if payload.get("graph"):
        from .visual_scene import GraphPanda
        from .graph_task import run_graph, surfaces
        if weights is None or world is None or lift_horizon is None:
            raise ValueError("任务图需要加载末端、物体和五步接触模型")
        if payload.get("action")=="preview":
            image = GraphPanda(seed).rgbd()
            return dict(objects=surfaces(image,graph=True),image=picture(image[0]),motion_authorized=False)
        if payload.get("action")!="run":
            raise ValueError("Invalid graph request")
        return run_graph(seed,payload.get("selection"),weights=weights,world=world,
                         contact=lift_horizon,fault=payload.get("fault"),runtime=True)
    if payload.get("stack"):
        from .visual_scene import StackPanda
        from .stack_task import surfaces,towers,run_stack
        if weights is None or world is None or lift_horizon is None:
            raise ValueError("堆叠任务需要加载末端、物体和五步接触模型")
        if payload.get("action")=="preview":
            image = StackPanda(seed).rgbd()
            return dict(objects=towers(surfaces(image)),image=picture(image[0]),motion_authorized=False)
        if payload.get("action")!="run":
            raise ValueError("Invalid stack request")
        return run_stack(seed,payload.get("selection"),weights=weights,world=world,
                         contact=lift_horizon,fault=payload.get("fault"),runtime=True)
    clutter = payload.get("clutter",False)
    dense = payload.get("dense",False)
    if type(dense) is not bool or type(clutter) is not bool:
        raise ValueError("Invalid scene type")
    clutter = clutter or dense
    if payload.get("action")=="preview":
        prompt = payload.get("prompt","")
        if not isinstance(prompt,str) or len(prompt)>100:
            raise ValueError("Invalid prompt")
        return dict(preview(seed,models,prompt.strip(),clutter,dense),
                    contact_ready=dense and weights is not None and world is not None and contact is not None, calibrated=weights is not None,risk_ready=clutter and weights is not None and world is not None)
    if payload.get("action")!="run" or type(payload.get("selection")) is not int:
        raise ValueError("Select a target")
    mode = payload.get("mode","jepa")
    if mode not in ("servo","jepa","calibrated","mpc","risk","contact") or (mode in ("calibrated","mpc") and weights is None):
        raise ValueError("Unknown or unavailable controller")
    result,_ = run_scene(seed,payload["selection"],runtime=True,
                         clutter=clutter,mode="jepa" if mode=="calibrated" else mode,fault=payload.get("fault"),
                         world=world,dense=dense,contact=contact, weights=weights if mode in ("calibrated","mpc","risk","contact") else None)
    result["mode"] = mode
    return result
