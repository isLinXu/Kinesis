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
from jepa_lab.protocol_v37 import (SUITES,HOLDOUT,ROUNDS,DEV,BLIND,ARMS,BANK,ROOT,OUT,MODEL,
                                    DATA,checkpoint,TASKS)
from jepa_lab.v36 import LearnedServo,Predictor
from jepa_lab.v37 import load
from jepa_lab.regrasp_v37 import SearchServo
from jepa_lab.dataset import extract_proprio9
from benchmarks.data_v37 import contacts,predicate
from benchmarks.run_v36 import manifest as previous
from types import SimpleNamespace


def manifest():
    if len(set(BLIND))!=2 or set(BLIND)&{*range(40),41,42,43,44,46,47,48,49,DEV}:
        raise ValueError("Reused start")
    prior = previous()
    files = [Path(__file__),checkpoint(1),checkpoint(2),ROOT/"benchmarks/data_v37.py"]
    files.extend(ROOT/f"jepa_lab/{n}.py" for n in ("features_v37","protocol_v37","net_v37","regrasp_v37",
                                                   "train_v37","v37"))
    prior["files"].update({f.name:digest(f) for f in files})
    training = [DATA/f"r{r}_{s}_{i}.json" for s,ids in TASKS.items() for i in ids for r in (1,2)]
    return dict(files=prior["files"],training={p.name:digest(p) for p in training},
                rounds=[list(v) for v in ROUNDS],dev=DEV,blind=list(BLIND),arms=list(ARMS),
                holdout=prior["holdout"],budgets=prior["budgets"],paired=BLIND[0],
                primary=prior["primary"],secondary=prior["secondary"],delay=2,
                slip="open for eight ticks starting at age 3 of first reached carry")


def run(env,state,language,suite,tid,init,arm,bank,visual,grounder,model,network):
    seed = 37000+init
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    initial = base.views(env,"full",None)
    settled = state_hash(np.r_[env.sim.data.qpos,env.sim.data.qvel])
    rgb = state_hash(initial)
    if arm=="v36":
        ctrl = LearnedServo(bank,language,"full",visual,grounder,model)
    else:
        mode = "no_correct" if arm=="slip_no_correct" else arm
        ctrl = SearchServo(bank,language,mode,visual,grounder,model,network,horizon(suite)-10)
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
    for tick in range(10,horizon(suite)):
        frames = base.views(env,"full",None) if ctrl.needs_views() else None
        dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128)) if ctrl.need_gate() else None
        phase,j,age = ctrl.phase,ctrl.slot,ctrl.age
        tr = ctrl.tracks[j]
        before = SimpleNamespace(pos=tr.pos.copy(),rot=tr.rot.copy())
        act = ctrl.control(extract_proprio9(obs),frames,dual)
        if not np.isfinite(act).all() or np.abs(act).max()>1.00001:
            raise ValueError("Invalid control")
        if (phase,j)!=(ctrl.phase,ctrl.slot):
            trace.append([tick,ctrl.slot,ctrl.phase])
        # Aligned predictions are scored on the same physical instant before stepping.
        if frames is not None:
            gt = geometry(env,goals[j])
            if np.linalg.norm(labels[j]["center"]-gt["center"])>.03:
                estimate = before
                if arm!="v36":
                    pos,rot = ctrl.estimate_pose
                    estimate = SimpleNamespace(pos=pos,rot=rot)
                moving.append(base.measure([estimate],[gt])[0])
                raw.append(base.measure([before],[gt])[0])
            if arm!="v36" and goals[j][0] in ("in","on"):
                grip,support = contacts(env,goals[j][1],bodies)
                physical.append([ctrl.grip,grip,ctrl.support,support])
        if len(goals)>1 and (j!=ctrl.slot or (phase=="retract" and ctrl.phase=="done")):
            checks.append([j,predicate(env,goals[j]),ctrl.completion if arm!="v36" else None])
        if phase=="release" and age==0 and goals[j][0] in ("in","on") and arm!="delay":
            releases.append((tick-10,j,ctrl.estimate()))
        if arm=="delay":
            queue.append(act)
            act = queue.popleft()
        if arm in ("slip","slip_no_correct"):
            if trigger is None and phase=="carry" and age==3:
                trigger = tick
            if trigger is not None and tick-trigger<8:
                act = act.copy()
                act[-1] = -1.
                forced += 1
        obs,_,done,_ = env.step(act)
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
    phys = np.array(physical)
    mse = ((phys[:,::2]-phys[:,1::2])**2).mean(0).tolist() if physical else None
    return dict(task=f"{suite}:{tid}",instruction=language,known=ctrl.known,arm=arm,init=init,
                seed=seed,state=state_hash(state),settled=settled,rgb=rgb,trigger=trigger,forced=forced,
                steps=tick+1,success=success,stable=success and all(post),post=post,
                trace=trace,counts=ctrl.counts,events=getattr(ctrl,"events",[]),
                gates=dict(ctrl.gates),retries=ctrl.retries,probes=probes,checks=checks,
                final=outcomes[-1],physical=len(physical),contact_mse=mse,
                moving=len(moving),error=np.mean(moving,0).tolist() if moving else None,
                raw=np.mean(raw,0).tolist() if raw else None)


@torch.no_grad()
def main():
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
        for tid in (range(10) if blind else (0,HOLDOUT[suite][0])):
            for init in (BLIND if blind else (DEV,)):
                for arm in (ARMS if init==BLIND[0] else ("full",)):
                    task = f"{suite}:{tid}"
                    if (task,init,arm) in seen:
                        continue
                    random.seed(37000+init)
                    np.random.seed(37000+init)
                    torch.manual_seed(37000+init)
                    env,states,language = scene(suite,tid)
                    try:
                        if (language in bank)!=(tid not in HOLDOUT[suite]):
                            raise ValueError("Invalid holdout")
                        hashes = [state_hash(s) for s in states]
                        if hashes.count(hashes[init])!=1:
                            raise ValueError("Duplicate start")
                        row = run(env,states[init],language,suite,tid,init,arm,bank,visual,detector,model,network)
                    finally:
                        env.close()
                    for prev in report["episodes"]:
                        if prev["task"]==task and prev["init"]==init:
                            if any(row[k]!=prev[k] for k in ("rgb","settled","state","seed")):
                                raise ValueError("Start mismatch")
                    report["episodes"].append(row)
                    if blind:
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
                        tmp.replace(path)
                    print("progress",suite,len(report["episodes"]),"" if blind else row["counts"])


if __name__=="__main__":
    main()
