"""One fresh environment per episode. Only completion counts are printed in blind mode."""
import argparse
from collections import deque
import json
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from benchmarks import run_v35 as base
from benchmarks.edge_v35 import safe_register, spatial_v34, v34
from benchmarks.data_v34 import scene, settle, image, state_hash, _parse_bddl_subgoals
from benchmarks.data_v35 import geometry
from benchmarks.run_v34 import horizon
from jepa_lab.protocol_v33 import digest
from jepa_lab.protocol_v46 import (SUITES,HOLDOUT,DEV,BLIND,ARMS,BANK,ROOT,OUT,MODEL,
                                    DATA,STARTS,WEIGHTS,MINE,FOCUS,NATURAL,TARGETS,arms,seed as stream_seed)
from jepa_lab.v36 import Predictor
from jepa_lab.v37 import load
from jepa_lab.v38 import load38
from jepa_lab.train_v38 import label
from jepa_lab.dataset import extract_proprio9
from benchmarks.data_v37 import contacts,predicate
from benchmarks.run_v45 import manifest as previous
from jepa_lab.v39 import Adaptive
from jepa_lab.uncertainty_v39 import load39
from jepa_lab.models_v38 import state as inputs
from benchmarks.data_v46 import prior as previous_resets
from benchmarks.mine_v40 import normal_force
from jepa_lab.contact_v40 import load40
from jepa_lab.v40 import ContactServo
from jepa_lab.protocol_v45 import OUT as PARENT
from benchmarks.wrench_v41 import local_wrench
from jepa_lab.v41 import ReviewServo
from jepa_lab.contact_v41 import load41
from benchmarks.tips_v42 import tips,DropAudit
from jepa_lab.contact_v42 import load42,predict
from jepa_lab.v42 import PhysicalServo
from benchmarks.mine_v43 import reduce_friction
from jepa_lab.value_v43 import load43,estimate as slip_estimate
from jepa_lab.v43 import Causal
from jepa_lab.v44 import Lifecycle
from jepa_lab.train_v44 import load44
from jepa_lab.v45 import Precision
from jepa_lab.train_v45 import load45
from jepa_lab.v46 import Persistent
from jepa_lab.train_v46 import load46
from types import SimpleNamespace


def path_for(s,i):
    return STARTS/f"{s}_{i}.json"


def manifest():
    prior = previous()
    if prior!=json.loads((PARENT/"manifest.json").read_text()):
        raise ValueError("Parent experiment changed")
    files = [Path(__file__),WEIGHTS,ROOT/"benchmarks/data_v46.py",ROOT/"benchmarks/mine_v46.py"]
    files.extend(ROOT/f"jepa_lab/{n}.py" for n in ("v46","review_v46","route_v46","train_v46","protocol_v46"))
    prior["files"].update({f.name:digest(f) for f in files})
    training = [DATA/f"{s}_{i}.json" for s,ids in FOCUS.items() for i in ids]
    starts = [path_for(s,i) for s in SUITES for i in range(10)]
    seeds,states = set(),set()
    layouts = {}
    extra_files = [DATA/"natural"/f"source_{s}_{i}.json" for s,i in TARGETS]
    for f in training+starts+extra_files:
        info = json.loads(f.read_text())
        entries = info["episodes"]
        nq = info["nq"]
        stem = f.stem.removeprefix("source_")
        if stem not in layouts:
            layouts[stem] = [np.array(v)[10:nq+1] for v in previous_resets(stem+".json")]
        required = (*MINE,DEV) if f in training else NATURAL if f in extra_files else BLIND
        suite,tid = stem.rsplit("_",1)
        if [e["stream"] for e in entries]!=list(required):
            raise ValueError("Stream mismatch")
        for e in entries:
            if (e["seed"] in seeds or e["sha"] in states or e["sha"]!=state_hash(e["state"])
                or not 0<=e["seed"]-stream_seed(e["stream"],suite,int(tid))<30):
                raise ValueError("Reused or invalid state")
            # All generated records use the same flattened state convention.
            layout = np.array(e["state"])[10:nq+1]
            if any(np.allclose(layout,other,rtol=0,atol=1e-5) for other in layouts.setdefault(stem,[])):
                raise ValueError("Layout repeated between training and blind streams")
            layouts[stem].append(layout)
            seeds.add(e["seed"])
            states.add(e["sha"])
    return dict(files=prior["files"],training={p.name:digest(p) for p in training},
                natural=list(NATURAL),natural_files={f.name:digest(f) for path in extra_files
                    for f in (path,path.with_name(path.name.removeprefix("source_")))},
                mined={p.name:digest(DATA/"mined"/p.name) for p in training},
                parent=digest(PARENT/"manifest.json"),
                starts={f.name:digest(f) for f in starts},train=list(MINE[:-2]),calibration=MINE[-2],validation=MINE[-1],dev=DEV,
                blind=list(BLIND),arms=list(ARMS),holdout=prior["holdout"],
                budgets=prior["budgets"],paired=list(BLIND),extra=list(BLIND[:2]),primary=prior["primary"],
                secondary=prior["secondary"],
                analysis="full minus v41, v42, v43, v44, v45 and combo; exact McNemar and 20000 task bootstrap draws, seed 460",friction=.30,delay=2,slip=prior["slip"])


def run(env,state,language,suite,tid,init,arm,bank,visual,grounder,model,network,learned,seed,committee,contact_model,physics,skills,values,table,model45,model46,ref):
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    initial = base.views(env,"full",None)
    settled = state_hash(np.r_[env.sim.data.qpos,env.sim.data.qvel])
    rgb = state_hash(initial)
    if ref is not None and (ref["rgb"]!=rgb or ref["settled"]!=settled):
        return None
    args = (bank,language,"full",visual,grounder,model,network,horizon(suite)-10,learned)
    if arm.endswith("v41"):
        ctrl = ReviewServo(*args,committees=committee,physics=physics,variant="full")
    elif arm.endswith("v42"):
        ctrl = PhysicalServo(*args,committees=committee,physics=physics,skills=skills,variant="full")
    elif arm.endswith("v43"):
        ctrl = Causal(*args,committees=committee,physics=physics,values=values,arm43="full")
    elif arm.endswith(("v44","combo")) or arm=="physical_only":
        mode = "physical_skills" if arm.endswith("combo") else "physical_only" if arm=="physical_only" else arm
        ctrl = Lifecycle(*args,committees=committee,physics=physics,values=values,mode=mode,table=table)
    elif arm.endswith('v45'):
        ctrl = Precision(*args,committees=committee,physics=physics,values=values,
                         tips45=skills,model45=model45,arm45=arm)
    else:
        ctrl = Persistent(*args,committees=committee,physics=physics,values=values,
                          tips45=skills,model45=model45,model46=model46,arm46=arm)
    ctrl.start_views(initial)
    goals = _parse_bddl_subgoals(env)
    labels = [geometry(env,g) for g in goals]
    bodies = [env.sim.model.body_id2name(int(i)) or "" for i in env.sim.model.geom_bodyid]
    if len(labels)!=len(ctrl.tracks):
        raise ValueError("Unpaired targets")
    queue = deque([np.array([0,0,0,0,0,0,-1.])]*2)
    trace,moving,raw,checks,physical = [],[],[],[],[]
    releases,outcomes,post = [],[],[]
    trigger = None
    forced = 0
    last_grip = -1.
    scores = []
    was_gripped = False
    carried = set()
    calibration = []
    forces = []
    readings = []
    friction = reduce_friction(env.sim,bodies,[g[1] for g in goals if g[0] in ("in","on")],.30) if arm.startswith("friction") else 0
    openings,slide,slip_scores = [],[],[]
    drops = [DropAudit() for g in goals]
    attempt = [DropAudit() for g in goals]
    history44 = []
    contact45 = []
    wrenches = []
    required_truth = []
    for tick in range(10,horizon(suite)):
        frames = base.views(env,"full",None) if ctrl.needs_views() else None
        dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128)) if ctrl.need_gate() else None
        phase,j,age = ctrl.phase,ctrl.slot,ctrl.age
        tr = ctrl.tracks[j]
        before = SimpleNamespace(pos=tr.pos.copy(),rot=tr.rot.copy())
        p = extract_proprio9(obs)
        audit = arm=="full" and tick%10==0 and phase!="done"
        if audit:
            pose = ctrl.initial[j]
            x = inputs(p,ctrl.hist[-1] if ctrl.hist else p,pose["center"],pose["dest"],
                       before.pos,phase,ctrl.ops[j])
        act = ctrl.control(p,frames,dual)
        if getattr(ctrl,"prob45",None) is not None:
            measured45 = tips(env.sim,bodies,goals[j][1])
            contact45.append([tick,j,ctrl.prob45,bool(min(measured45[:2])>.1)])
        if len(getattr(ctrl,"preconditions",[]))>len(required_truth):
            required_truth.append(predicate(env,goals[j]))
        if not np.isfinite(act).all() or np.abs(act).max()>1.00001:
            raise ValueError("Invalid control")
        if (phase,j)!=(ctrl.phase,ctrl.slot):
            trace.append([tick,ctrl.slot,ctrl.phase])
        # Aligned predictions are scored on the same physical instant before stepping.
        if frames is not None:
            gt = geometry(env,goals[j])
            if np.linalg.norm(labels[j]["center"]-gt["center"])>.03:
                pos,rot = ctrl.estimate_pose
                estimate = SimpleNamespace(pos=pos,rot=rot)
                moving.append(base.measure([estimate],[gt])[0])
                raw.append(base.measure([before],[gt])[0])
            if goals[j][0] in ("in","on"):
                grip,support = contacts(env,goals[j][1],bodies)
                physical.append([ctrl.grip,grip,ctrl.support,support])
        if len(goals)>1 and (j!=ctrl.slot or (phase!="done" and ctrl.phase=="done")):
            checks.append([j,predicate(env,goals[j]),ctrl.verdict])
        finger = contacts(env,goals[j][1],bodies)
        if (frames is not None or j!=ctrl.slot) and phase!="done":
            truth = predicate(env,goals[j])
            if truth is not None:
                event = dict(phase=phase,complete=truth,touch=finger)
                scores.append([ctrl.verdict,truth,ctrl.failure,j,event,j in carried])
        if finger[0] and phase in ("lift","carry"):
            carried.add(j)
        if (last_grip>0 and act[-1]<0 and phase in ("place","release","insert")
                and goals[j][0] in ("in","on") and not arm.startswith("delay")):
            releases.append((tick-10,j,ctrl.estimate()))
        if last_grip>0 and act[-1]<0:
            openings.append([tick,j,phase,ctrl.phase])
        last_grip = act[-1]
        if arm.startswith("delay"):
            queue.append(act)
            act = queue.popleft()
        if arm.startswith("slip"):
            if trigger is None and phase=="carry" and age==3:
                trigger = tick
                was_gripped = bool(contacts(env,goals[j][1],bodies)[0])
            if trigger is not None and tick-trigger<8:
                act = act.copy()
                act[-1] = -1.
                forced += 1
        if audit:
            old_pos = geometry(env,goals[j])["center"]
            xt = torch.as_tensor(x,dtype=torch.float32)
            at = torch.as_tensor(act,dtype=torch.float32)
            moves = torch.stack([net(xt,at)[0][:6] for net in ctrl.world.members])*10
        # Do not label a planned release or recovery opening as the cause of loss.
        if phase not in ("lift","carry") or act[-1]<0 and not (trigger is not None and tick-trigger<8):
            attempt[j] = DropAudit()
        obs,_,done,_ = env.step(act)
        if goals[j][0] in ("in","on") and phase!="done":
            fingers = tips(env.sim,bodies,goals[j][1])
            if phase in ("lift","carry"):
                speed = max(fingers[2:])
                if speed>.03:
                    slide.append([tick,j,speed])
                if arm in ("full","friction","slip"):
                    slip_scores.append([slip_estimate(values["slip"],ctrl.latest43,24)[0],int(speed>.03)])
            q = extract_proprio9(obs)
            pos = geometry(env,goals[j])["center"]
            elevated = pos[2]-labels[j]["center"][2]>.025
            drops[j].step(tick,phase,fingers,pos-q[:3],elevated)
            if phase in ("lift","carry"):
                d = attempt[j]
                d.step(tick,phase,fingers,pos-q[:3],elevated)
                if d.drop==tick:
                    history44.append([tick,j,phase,None])
                if d.held==2:
                    for event in reversed(history44):
                        if event[1]==j and event[-1] is None:
                            event[-1] = tick
                            break
        if audit:
            tool = torch.cat([xt,xt.new_tensor(p[3:7])])
            point = tips(env.sim,bodies,goals[j][1])
            readings.append([predict(skills,tool,act)[:4].tolist(),point])
            measured = local_wrench(env.sim,bodies,extract_proprio9(obs))
            wrenches.append([physics[0].predict(tool,act)[0].tolist(),measured.tolist()])
            predicted = contact_model.predict(xt,act)[0]
            forces.append([predicted,normal_force(env.sim,bodies)])
            delta = np.r_[extract_proprio9(obs)[:3]-p[:3],geometry(env,goals[j])["center"]-old_pos]*1000
            calibration.append([float(moves.std(0,unbiased=False).norm()),
                                float(np.linalg.norm(moves.mean(0).numpy()-delta))])
        success = bool(env.check_success())
        outcomes.append([predicate(env,g) for g in goals])
        if done or success:
            break
    if success:
        for t in range(10):
            env.step(np.array([0,0,0 if t<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
            outcomes.append([predicate(env,g) for g in goals])
    probes = [[score,all(y[j] for y in outcomes[t+5:t+10])] for t,j,score in releases
              if t+10<=len(outcomes)]
    if scores:
        scores = [[v,truth,pred,label(event,dict(op=goals[j][0],final=outcomes[-1][j]),held)]
                  for v,truth,pred,j,event,held in scores]
    phys = np.array(physical)
    mse = ((phys[:,::2]-phys[:,1::2])**2).mean(0).tolist() if physical else None
    return dict(task=f"{suite}:{tid}",instruction=language,known=ctrl.known,arm=arm,init=init,
                log46=getattr(ctrl,"log46",[]),routes46=getattr(ctrl,"routes46",[]),
                support46=getattr(ctrl,"support46",[]),
                decisions45=getattr(ctrl,"decisions45",[]),plans45=getattr(ctrl,"plans45",[]),contact45=contact45,
                history44=history44,states44=getattr(ctrl,"states44",[]),events44=getattr(ctrl,"events44",[]),
                actions43=[[t+9,*rest] for t,*rest in getattr(ctrl,"actions43",[])],
                openings=openings,slide=slide,slip_scores=slip_scores,friction=friction,
                evidence=getattr(ctrl,"evidence",[]),readings=readings,
                drops=[[d.drop,d.reacquired] for d in drops],
                wrenches=wrenches,reviews=getattr(ctrl,"reviews",[]),forces=forces,required_truth=required_truth,preconditions=getattr(ctrl,"preconditions",[]),
                uncertainty=ctrl.uncertainties,calibration=calibration,
                specialized=getattr(ctrl,"specialized",False),was_gripped=was_gripped,
                decisions=getattr(ctrl,"log",[]),scores=scores,
                seed=seed,state=state_hash(state),settled=settled,rgb=rgb,trigger=trigger,forced=forced,
                steps=tick+1,success=success,stable=success and all(post),post=post,
                trace=trace,counts=ctrl.counts,events=getattr(ctrl,"events",[]),
                gates=dict(ctrl.gates),retries=ctrl.retries,probes=probes,checks=checks,
                final=outcomes[-1],physical=len(physical),contact_mse=mse,
                moving=len(moving),error=np.mean(moving,0).tolist() if moving else None,
                raw=np.mean(raw,0).tolist() if raw else None)


@torch.no_grad()
def main(dev_tasks=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("dev","seal","blind"))
    parser.add_argument("--suites",nargs="+",choices=SUITES,default=SUITES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    lock = OUT/"manifest.json"
    if args.mode=="seal":
        spec = manifest()
        with lock.open("x") as f:
            json.dump(spec,f,indent=2)
            f.write("\n")
        return
    blind = args.mode=="blind"
    if blind and manifest()!=json.loads(lock.read_text()):
        raise ValueError("Changed manifest")
    spatial_v34.register = v34.register = safe_register
    lab = base.Lab()
    cv2.setNumThreads(1)
    visual = base.VisualGate(lab,base.load(2,lab))
    detector = base.Grounder()
    bank = base.unpack(torch.load(BANK,weights_only=True))
    model = Predictor(MODEL)
    network = load(2)
    learned = load38()
    committee = load39()
    contact_model = load40()
    physics = load41()
    skills = load42()
    values = load43()
    table = load44()
    model45 = load45()
    model46 = load46()
    import mujoco
    for suite in args.suites:
        path = OUT/f"{suite}.json"
        report = dict(suite=suite,lock=digest(lock) if blind else None,device=str(lab.device),
                      mujoco=mujoco.__version__,episodes=[])
        if blind and path.exists():
            old = json.loads(path.read_text())
            if {**old,"episodes":[]}!=report:
                raise ValueError("Mixed results")
            report = old
        seen = {(r["task"],r["init"],r["arm"]) for r in report["episodes"]}
        for tid in (range(10) if blind else dev_tasks if dev_tasks else {"libero_object":(1,), "libero_goal":(2,9),"libero_10":(5,9)}.get(suite,())):
            for init in (BLIND if blind else (DEV,)):
                for arm in (arms(init) if blind else ("full",)):
                    task = f"{suite}:{tid}"
                    if (task,init,arm) in seen:
                        continue
                    key = stream_seed(init,suite,tid)
                    if blind:
                        source = json.loads(path_for(suite,tid).read_text())
                        record = source["episodes"][BLIND.index(init)]
                        key = record["seed"]
                    if not blind:
                        source = json.loads((DATA/f"{suite}_{tid}.json").read_text())
                        record = source["episodes"][-1]
                        key = record["seed"]
                    ref = next((r for r in report["episodes"] if r["task"]==task and r["init"]==init),None)
                    for attempt in range(3):
                        random.seed(key)
                        np.random.seed(key)
                        torch.manual_seed(key)
                        env,states,language = scene(suite,tid)
                        try:
                            if (language in bank)!=(tid not in HOLDOUT[suite]) or language!=source["language"]:
                                raise ValueError("Invalid prompt")
                            state = np.asarray(record["state"])
                            if any(state_hash(s)==state_hash(state) for s in states):
                                raise ValueError("Reused official state")
                            row = run(env,state,language,suite,tid,init,arm,bank,visual,detector,
                                      model,network,learned,key,committee,contact_model,physics,skills,values,table,model45,model46,ref)
                        finally:
                            env.close()
                        if row is not None:
                            row["reset_retries"] = attempt
                            break
                    else:
                        raise ValueError("Reproduce paired reset before taking any action")
                    for prev in report["episodes"]:
                        if prev["task"]==task and prev["init"]==init:
                            if any(row[k]!=prev[k] for k in ("rgb","settled","state","seed")):
                                raise ValueError("Start mismatch")
                    report["episodes"].append(row)
                    if blind:
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(report,separators=(",",":"),allow_nan=False)+"\n")
                        tmp.replace(path)
                    print("progress",suite,len(report["episodes"]),"" if blind else (tid,row["success"],row["stable"],row["counts"]["found46"],row["counts"]["plan46"],row["log46"][:2],row["post"],row["routes46"][:1]))


if __name__=="__main__":
    main()
