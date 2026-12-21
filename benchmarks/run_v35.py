"""Sealed, paired LIBERO 40 task evaluation. No scores printed in blind mode."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL","glfw")
import cv2
import numpy as np
import torch

from benchmarks.collect_v32 import Lab
from benchmarks.data_v34 import image, scene, settle, state_hash, _parse_bddl_subgoals
from benchmarks.data_v35 import geometry
from benchmarks.run_v34 import horizon
from jepa_lab.dataset import extract_proprio9
from jepa_lab.ground_v35 import Grounder
from jepa_lab.protocol_v33 import checkpoint,digest
from jepa_lab.protocol_v35 import (SUITES, TRAIN, DEV, BLIND, ARMS, HOLDOUT, OUT, BANK, ROOT, CKPT)
from jepa_lab.v33 import load
from jepa_lab.v34 import VisualGate, unpack
from jepa_lab.v35 import OpenServo,stability


def manifest():
    from huggingface_hub import hf_hub_download
    from jepa_lab.ground_v35 import MODEL_ID
    files = [Path(__file__),CKPT,checkpoint(2),BANK]
    files.extend(Path(hf_hub_download(MODEL_ID,name,local_files_only=True)) for name in
                 ("model.safetensors","config.json","tokenizer.json","preprocessor_config.json"))
    files.extend(ROOT/f"jepa_lab/{name}.py" for name in (
        "protocol_v35","v35","ground_v35","track_v35","train_v35","v34","v33","v32","v31",
        "spatial_v34","dataset","models_v3"))
    files.extend(ROOT/f"benchmarks/{name}.py" for name in (
        "collect_v32","data_v34","data_v35","run_v34","official/jepa_mpc_policy","official/suite_libero"))
    if set(BLIND)&set((*TRAIN,DEV,21,31,41,34,43,48)) or min(BLIND)<35:
        raise ValueError("Invalid split")
    return dict(train=list(TRAIN),dev=DEV,blind=list(BLIND),arms=list(ARMS),
                holdout={k:list(v) for k,v in HOLDOUT.items()},
                budgets={s:horizon(s) for s in SUITES},paired_init=BLIND[0],post_steps=10,
                primary="first success",secondary="all ten post-release steps successful",
                files={f.name:digest(f) for f in files})


def perturb(rgb,rng):
    out = np.clip(rgb.astype(np.float32)*.72+rng.normal(0,6,rgb.shape),0,255).astype(np.uint8)
    scale = len(rgb)//128
    out[47*scale:63*scale,53*scale:75*scale] = 92
    return out


def views(env,arm,rng):
    frames = [image(env)]
    if arm!="single":
        frames.append(image(env,"birdview"))
    return [perturb(im,rng) for im in frames] if arm=="visual_noise" else frames


def measure(tracks,labels):
    err = []
    for tr,y in zip(tracks,labels):
        theta = np.arccos(np.clip((np.trace(tr.rot.T@y["rot"])-1)/2,-1.,1.))
        err.append([float(np.linalg.norm(tr.pos-y["center"])*1000),float(np.degrees(theta))])
    return err


def episode(env,state,language,suite,tid,init,arm,bank,visual,grounder):
    seed = 35000+init
    rng = np.random.default_rng(seed)
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    ctrl = OpenServo(bank,language,arm,visual,grounder)
    ctrl.start_views(views(env,arm,rng))
    # Ground truth is available only on the evaluator side, after visual initialization.
    goals = _parse_bddl_subgoals(env)
    labels = [geometry(env,g) for g in goals]
    initial = measure(ctrl.tracks,labels)
    errs, moving, identity = [], [], []
    queue = deque([np.array([0,0,0,0,0,0,-1.])]*2)
    for tick in range(10,horizon(suite)):
        frames = views(env,arm,rng) if ctrl.needs_views() else None
        dual = None
        if ctrl.need_gate():
            dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128))
            if arm=="visual_noise":
                dual = tuple(perturb(im,rng) for im in dual)
        action = ctrl.control(extract_proprio9(obs),frames,dual)
        if not np.isfinite(action).all() or np.abs(action).max()>1.00001:
            raise ValueError("Invalid control")
        if frames is not None:
            current = [geometry(env,g) for g in goals]
            errors = measure(ctrl.tracks,current)
            errs.extend(errors)
            for k,y in enumerate(current[:len(errors)]):
                if np.linalg.norm(y["center"]-labels[k]["center"])>.03:
                    moving.append(errors[k])
            if len(current)>1 and len(current)==len(ctrl.tracks):
                dist = np.array([[np.linalg.norm(t.pos-y["center"]) for y in current] for t in ctrl.tracks])
                identity.append(float((dist.argmin(1)==np.arange(len(current))).mean()))
        if arm=="delay":
            queue.append(action)
            action = queue.popleft()
        obs,_,done,_ = env.step(action)
        success = bool(env.check_success())
        if done or success:
            break
    post = []
    forecast = None
    inspections = []
    if success:
        def inspect(obs,ticks):
            frames = views(env,arm,rng)
            track = ctrl.tracks[ctrl.slot]
            if arm!="no_track":
                track.update(frames,extract_proprio9(obs),False,ticks)
            return stability(track,ctrl.pose["dest"],track.recheck(frames))
        if arm!="no_verify":
            forecast = inspect(obs,ctrl.step-ctrl.last_update)
        for t in range(10):
            obs,_,_,_ = env.step(np.array([0,0,0 if t<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
            if arm!="no_verify" and t in (4,9):
                inspections.append(inspect(obs,5))
    return dict(task=f"{suite}:{tid}",instruction=language,init=init,state=state_hash(state),
                seed=seed,known=ctrl.known,steps=tick+1,success=success,stable=success and all(post),
                post=post,forecast=forecast,inspections=inspections,
                goals=len(goals),releases=ctrl.releases,rechecks=ctrl.forecasts,retries=ctrl.retries,counts=ctrl.counts,
                phases=dict(ctrl.phase_counts),gates=dict(ctrl.gates),slots=len(ctrl.tracks),
                flow_updates=sum(t.updates for t in ctrl.tracks),
                lost=sum(t.lost for t in ctrl.tracks),initial=initial,windows=len(errs),
                error=np.mean(errs,0).tolist(),moving=len(moving),
                moving_error=np.mean(moving,0).tolist() if moving else None,
                identity=float(np.mean(identity)) if identity else None)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode",choices=("dev","seal","blind"))
    ap.add_argument("--suites",nargs="+",choices=SUITES,default=list(SUITES))
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=list(ARMS))
    args = ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    lock = OUT/"manifest.json"
    if args.mode=="seal":
        with lock.open("x") as f:
            json.dump(manifest(),f,indent=2)
            f.write("\n")
        return
    blind = args.mode=="blind"
    if blind and json.loads(lock.read_text())!=manifest():
        raise ValueError("Changed protocol")
    lab = Lab()
    cv2.setNumThreads(1)
    visual = VisualGate(lab,load(2,lab))
    grounder = Grounder()
    bank = unpack(torch.load(BANK,map_location="cpu",weights_only=True))
    import mujoco
    dest = OUT if blind else OUT/"dev"
    dest.mkdir(exist_ok=True)
    for suite in args.suites:
        path = dest/f"{suite}.json"
        report = dict(suite=suite,lock=digest(lock) if blind else None,
                      device=str(lab.device),mujoco=mujoco.__version__,episodes=[])
        if blind and path.exists():
            old = json.loads(path.read_text())
            if {**old,"episodes":[]}!=report:
                raise ValueError("Mixed results")
            report = old
        done = {(r["task"],r["init"],r["arm"]) for r in report["episodes"]}
        for tid in (range(10) if blind else (0,HOLDOUT[suite][0])):
            pending = [(i,a) for i in (BLIND if blind else (DEV,)) for a in args.arms
                       if (i!=BLIND[-1] or a=="full") and (f"{suite}:{tid}",i,a) not in done]
            if not pending:
                continue
            env,states,language = scene(suite,tid)
            try:
                if (language in bank)!=(tid not in HOLDOUT[suite]):
                    raise ValueError("Holdout mismatch")
                hashes = [state_hash(s) for s in states]
                if any(hashes.count(hashes[i])!=1 for i in BLIND):
                    raise ValueError("Repeated start")
                for init,arm in pending:
                    r = episode(env,states[init],language,suite,tid,init,arm,bank,visual,grounder)
                    r["arm"] = arm
                    report["episodes"].append(r)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
                    tmp.replace(path)
                    print("progress",suite,len(report["episodes"]),"" if blind else
                          (tid,arm,r["success"],r["counts"],r["initial"]),flush=True)
            finally:
                env.close()


if __name__=="__main__":
    main()
