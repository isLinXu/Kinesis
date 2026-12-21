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
from jepa_lab.protocol_v36 import SUITES,HOLDOUT,TRAIN,DEV,BLIND,ARMS,BANK,ROOT,OUT,MODEL,DATA
from jepa_lab.v36 import LearnedServo,Predictor
from jepa_lab.dataset import extract_proprio9


def manifest():
    if len(set(BLIND))!=2 or set(BLIND)&{*range(35),37,38,39,41,42,43,46,47,48,DEV,*TRAIN}:
        raise ValueError("Reused start")
    files = [Path(__file__),MODEL,ROOT/"benchmarks/edge_v35.py",ROOT/"benchmarks/data_v36.py"]
    files += [ROOT/f"jepa_lab/{n}.py" for n in ("protocol_v36","v36","spatial_v36","train_v36")]
    if len(list(DATA.glob("*.json")))!=44:
        raise ValueError("Incomplete data")
    hashes = base.manifest()["files"]
    hashes.update({f.name:digest(f) for f in files})
    return dict(files=hashes,training={f.name:digest(f) for f in sorted(DATA.glob("*.json"))},
                train=list(TRAIN),dev=DEV,blind=list(BLIND),arms=list(ARMS),
                holdout={s:list(ids) for s,ids in HOLDOUT.items()},
                budgets={s:horizon(s) for s in SUITES},paired=BLIND[0],
                primary="first success",secondary="ten consecutive successes during open and retreat",
                release="pre-open score vs successful steps 6-10, single-stage placements",
                mask="all RGB streams at control ticks [30,48) and [140,158)",delay=2)


def blackout(tick,arm):
    return arm in ("occlusion","occluded_no_memory") and (30<=tick<48 or 140<=tick<158)


def run(env,state,language,suite,tid,init,arm,bank,visual,grounder,model):
    seed = 36000+init
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    initial = base.views(env,"full",None)
    settled = state_hash(np.r_[env.sim.data.qpos,env.sim.data.qvel])
    rgb = state_hash(initial)
    if arm=="v35":
        ctrl = base.OpenServo(bank,language,"full",visual,grounder)
    else:
        mode = "no_memory" if arm=="occluded_no_memory" else arm
        ctrl = LearnedServo(bank,language,mode,visual,grounder,model)
    ctrl.start_views(initial)
    goals = _parse_bddl_subgoals(env)
    labels = [geometry(env,g) for g in goals]
    errors = base.measure(ctrl.tracks,labels)
    if len(labels)!=len(ctrl.tracks):
        raise ValueError("Unpaired targets")
    destinations = [float(np.linalg.norm(v["dest"]-g["dest"])*1000)
                    for v,g in zip(ctrl.initial,labels)]
    queue = deque([np.array([0,0,0,0,0,0,-1.])]*2)
    trace,identity,visible,moving = [],[],[],[]
    predictions,results = [],[]
    post = []
    terminal = None
    masked = 0
    for tick in range(10,horizon(suite)):
        blank = blackout(tick-10,arm)
        masked += int(blank)
        frames = None
        if ctrl.needs_views():
            frames = [np.full_like(im,96) for im in initial] if blank else base.views(env,"full",None)
        dual = None
        if ctrl.need_gate():
            dual = ((np.full((128,128,3),96,np.uint8),)*2 if blank else
                    (image(env,size=128),image(env,"robot0_eye_in_hand",128)))
        p = extract_proprio9(obs)
        phase,j = ctrl.phase,ctrl.slot
        act = ctrl.control(p,frames,dual)
        if not np.isfinite(act).all() or np.abs(act).max()>1.00001:
            raise ValueError("Invalid control")
        if (phase,j)!=(ctrl.phase,ctrl.slot):
            trace.append([tick,ctrl.slot,ctrl.phase])
        if frames is not None and not blank:
            truth = [geometry(env,g) for g in goals]
            for k,e in enumerate(base.measure(ctrl.tracks,truth)):
                if np.linalg.norm(labels[k]["center"]-truth[k]["center"])>.03:
                    moving.append(e)
            if len(goals)>1:
                dist = np.array([[np.linalg.norm(t.pos-g["center"]) for g in truth] for t in ctrl.tracks])
                accuracy = float((dist.argmin(1)==np.arange(len(goals))).mean())
                identity.append(accuracy)
                if 48<=tick-10<66 or 158<=tick-10<176:
                    visible.append(accuracy)
        if arm=="delay":
            queue.append(act)
            act = queue.popleft()
        if phase=="release" and len(goals)==1 and arm not in ("no_risk","v35","delay") and ctrl.age==1:
            predictions.append([tick,ctrl.estimate()])
        obs,_,done,_ = env.step(act)
        success = bool(env.check_success())
        results.append(success)
        if done or success:
            break
    if success:
        if (arm not in ("v35","no_risk","delay") and len(goals)==1 and
            ctrl.phase in ("lift","carry","place","release") and not predictions):
            ctrl.hist.append(extract_proprio9(obs))
            terminal = ctrl.estimate()
        for t in range(10):
            env.step(np.array([0,0,0 if t<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
    outcomes = results+post
    probes = [[score,all(outcomes[t-10+5:t-10+10])] for t,score in predictions
              if t-10+10<=len(outcomes)]
    return dict(task=f"{suite}:{tid}",instruction=language,known=ctrl.known,arm=arm,init=init,
                seed=seed,state=state_hash(state),settled=settled,rgb=rgb,masked=masked,
                steps=tick+1,success=success,stable=success and all(post),post=post,
                terminal=terminal,initial=errors,destination=destinations,trace=trace,counts=ctrl.counts,
                gates=dict(ctrl.gates),retries=ctrl.retries,probes=probes,
                identity=float(np.mean(identity)) if identity else None,
                reappearance=float(np.mean(visible)) if visible else None,
                moving=len(moving),error=np.mean(moving,0).tolist() if moving else None)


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
                    random.seed(36000+init)
                    np.random.seed(36000+init)
                    torch.manual_seed(36000+init)
                    env,states,language = scene(suite,tid)
                    try:
                        if (language in bank)!=(tid not in HOLDOUT[suite]):
                            raise ValueError("Invalid holdout")
                        hashes = [state_hash(s) for s in states]
                        if hashes.count(hashes[init])!=1:
                            raise ValueError("Duplicate start")
                        row = run(env,states[init],language,suite,tid,init,arm,bank,visual,detector,model)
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
