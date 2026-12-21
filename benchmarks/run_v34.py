"""Locked visual-only trials. Print progress counts only during blind runs."""
import argparse
import json
from pathlib import Path
import sys
import hashlib
import os
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v34 import scene,image,state_hash,label,_parse_bddl_subgoals,settle
from benchmarks.v31_diagnostics import Diagnostics,failure_stage
from jepa_lab.dataset import LIBERO_BENCH_TASKS,extract_proprio9
from jepa_lab.protocol_v34 import BLIND,DEV,TRAIN,ARMS,OUT,ROOT,BANK,CKPT,SETTLE
from jepa_lab.protocol_v33 import checkpoint,digest
from jepa_lab.v34 import Servo,VisualGate,unpack
from jepa_lab.spatial_v34 import errors


def horizon(suite):
    return 460 if suite=="libero_10" else 360 if suite=="libero_goal" else 220


def manifest():
    files = [Path(__file__),CKPT,checkpoint(2),BANK]
    files += [ROOT/name for name in (
        "jepa_lab/v34.py","jepa_lab/protocol_v34.py","jepa_lab/spatial_v34.py",
        "jepa_lab/train_v34.py","benchmarks/data_v34.py","benchmarks/augment_v34.py",
        "jepa_lab/v33.py","jepa_lab/v32.py","jepa_lab/v31.py","jepa_lab/dataset.py",
        "jepa_lab/models_v3.py","benchmarks/official/jepa_mpc_policy.py",
        "benchmarks/official/suite_libero.py","benchmarks/v31_diagnostics.py",
        "benchmarks/collect_v32.py","jepa_lab/protocol_v33.py","jepa_lab/protocol_v32.py")]
    if set(BLIND)&set(TRAIN+DEV+(31,41)) or len(set(BLIND))!=len(BLIND):
        raise ValueError("Split overlap")
    return dict(train=list(TRAIN),dev=list(DEV),blind=list(BLIND),arms=list(ARMS),
                tasks=[f"{s}:{i}" for s,i in LIBERO_BENCH_TASKS],
                budgets={s:horizon(s) for s,_ in LIBERO_BENCH_TASKS},post_steps=10,
                primary="first LIBERO success",secondary="all ten open-gripper post steps successful",
                files={p.name:digest(p) for p in files})


def seal():
    OUT.mkdir(parents=True,exist_ok=True)
    path = OUT/"manifest.json"
    with path.open("x") as f:
        json.dump(manifest(),f,indent=2)
        f.write("\n")


def episode(env,state,language,init,suite,arm,bank,visual):
    seed = 34000+init
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    policy = Servo(bank,language,arm,visual)
    policy.start(image(env))
    diag = Diagnostics(env)
    goals = _parse_bddl_subgoals(env)
    truth = [label(env,g) for g in goals]
    attempts = []
    policy.phase_counts["settle"] = SETTLE
    for step in range(SETTLE,horizon(suite)):
        rgb = image(env) if policy.need_image() else None
        dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128)) if policy.need_gate() else None
        p = extract_proprio9(obs)
        before = policy.retries
        action = policy.act(p,rgb,dual)
        if before!=policy.retries:
            attempts.append(dict(step=step,slot=policy.slot,contact=False,bilateral=False))
        if not np.isfinite(action).all() or np.max(np.abs(action))>1.00001:
            raise ValueError("Invalid action")
        obs,_,done,_ = env.step(action)
        old = [(t["contact_steps"],t["grasp_steps"]) for t in diag.targets]
        diag.update(obs,step+1)
        if attempts and step-attempts[-1]["step"]<60:
            a = attempts[-1]
            t = diag.targets[a["slot"]]
            c,g = old[a["slot"]]
            a["contact"] |= t["contact_steps"]>c
            a["bilateral"] |= t["grasp_steps"]>g
        success = bool(env.check_success())
        if success or done:
            break
    post = []
    if success:
        for tick in range(10):
            env.step(np.array([0,0,0 if tick<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
    return dict(seed=seed,init=init,state=state_hash(state),steps=step+1,success=success,
                post=post,stable=success and all(post),attempts=attempts,slots=policy.slot+1,
                stage=failure_stage(diag.targets,success),targets=diag.targets,
                localization=[errors(y,t) for y,t in zip(policy.initial,truth,strict=True)],
                phases=dict(policy.phase_counts),gates=dict(policy.gates),releases=policy.releases)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms",choices=ARMS,nargs="+",default=list(ARMS))
    parser.add_argument("--mode",choices=["seal","dev","blind"],required=True)
    args = parser.parse_args()
    if args.mode=="seal":
        seal()
        return
    blind = args.mode=="blind"
    lock = OUT/"manifest.json"
    if blind and json.loads(lock.read_text())!=manifest():
        raise ValueError("Protocol or weight change")
    from benchmarks.collect_v32 import Lab
    from jepa_lab.v33 import load
    import mujoco
    lab = Lab()
    visual = VisualGate(lab,load(2,lab))
    bank = unpack(torch.load(BANK,map_location="cpu",weights_only=True))
    reports = {}
    dest = OUT if blind else OUT/"dev"
    dest.mkdir(parents=True,exist_ok=True)
    for arm in args.arms:
        path = dest/f"{arm}.json"
        report = dict(arm=arm,lock=digest(lock) if blind else None,
                      device=str(lab.device),mujoco=mujoco.__version__,episodes=[])
        if path.exists() and blind:
            previous = json.loads(path.read_text())
            if {**previous,"episodes":[]}!=report:
                raise ValueError("Incompatible trial")
            report = previous
        reports[arm] = report
    for suite,tid in LIBERO_BENCH_TASKS:
        spec = f"{suite}:{tid}"
        env,states,language = scene(suite,tid)
        try:
            for init in (BLIND if blind else DEV[:1]):
                for arm in args.arms:
                    r = reports[arm]
                    if any(e["task"]==spec and e["init"]==init for e in r["episodes"]):
                        continue
                    row = episode(env,states[init],language,init,suite,arm,bank,visual)
                    row.update(task=spec,instruction=language)
                    r["episodes"].append(row)
                    path = dest/f"{arm}.json"
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
                    tmp.replace(path)
                    print(arm,len(r["episodes"]),"" if blind else (spec,row["stage"],row["steps"]),flush=True)
        finally:
            env.close()


if __name__=="__main__":
    main()
