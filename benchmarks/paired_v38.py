"""Missing clean controls for v3.8. Read frozen resets, never the ongoing outcome files."""
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from benchmarks import run_v38 as trial
from jepa_lab.fusion_v36 import FusionServo
from jepa_lab.protocol_v33 import digest

OUT = trial.OUT.with_name("v38_paired")
LOCK = OUT/"manifest.json"
ROOT = trial.ROOT


def protocol():
    parent = trial.OUT/"manifest.json"
    if trial.manifest()!=json.loads(parent.read_text()):
        raise ValueError("Original protocol changed")
    code = digest(ROOT/"jepa_lab/fusion_v36.py")
    if code!=json.loads((OUT.parent/"v36_paired/candidate.json").read_text())["code"]:
        raise ValueError("FusionServo changed")
    return dict(parent=digest(parent),driver=digest(Path(__file__)),fusion=code,
                extra={"fusion":[388,389],"v37":[389]},shards=2)


def fusion(env,state,language,suite,tid,start,bank,visual,detector,model,seed):
    """Mirror the unperturbed v3.8 loop, omitting v3.7-specific model diagnostics."""
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = trial.settle(env)
    initial = trial.base.views(env,"full",None)
    settled = trial.state_hash(np.r_[env.sim.data.qpos,env.sim.data.qvel])
    rgb = trial.state_hash(initial)
    ctrl = FusionServo(bank,language,"full",visual,detector,model)
    ctrl.start_views(initial)
    goals = trial._parse_bddl_subgoals(env)
    if len(goals)!=len(ctrl.tracks):
        raise ValueError("Unpaired targets")
    trace,post = [],[]
    for tick in range(10,trial.horizon(suite)):
        frames = trial.base.views(env,"full",None) if ctrl.needs_views() else None
        dual = ((trial.image(env,size=128),trial.image(env,"robot0_eye_in_hand",128))
                if ctrl.need_gate() else None)
        before = ctrl.phase,ctrl.slot
        act = ctrl.control(trial.extract_proprio9(obs),frames,dual)
        if not np.isfinite(act).all() or np.abs(act).max()>1.00001:
            raise ValueError("Invalid control")
        if before!=(ctrl.phase,ctrl.slot):
            trace.append([tick,ctrl.slot,ctrl.phase])
        obs,_,done,_ = env.step(act)
        success = bool(env.check_success())
        if done or success:
            break
    if success:
        for t in range(10):
            env.step(np.array([0,0,0 if t<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
    return dict(task=f"{suite}:{tid}",instruction=language,known=ctrl.known,arm="fusion",init=start,
                seed=seed,state=trial.state_hash(state),settled=settled,rgb=rgb,trigger=None,forced=0,
                steps=tick+1,success=success,stable=success and all(post),post=post,trace=trace,
                counts=ctrl.counts,gates=dict(ctrl.gates),retries=ctrl.retries,
                final=[trial.predicate(env,g) for g in goals])


@torch.no_grad()
def main(arg):
    import mujoco
    spec = protocol()
    OUT.mkdir(exist_ok=True)
    if arg=="seal":
        with LOCK.open("x") as f:
            f.write(json.dumps(spec,indent=2)+"\n")
        return
    shard = int(arg)
    if shard not in range(spec["shards"]) or spec!=json.loads(LOCK.read_text()):
        raise ValueError("Invalid shard or changed inputs")
    trial.spatial_v34.register = trial.v34.register = trial.safe_register
    lab = trial.base.Lab()
    trial.cv2.setNumThreads(1)
    visual = trial.base.VisualGate(lab,trial.base.load(2,lab))
    detector = trial.base.Grounder()
    bank = trial.base.unpack(torch.load(trial.BANK,weights_only=True))
    model = trial.Predictor(trial.MODEL)
    network = trial.load(2)
    for suite in ("libero_10","libero_goal","libero_object","libero_spatial"):
        for tid in range(shard,10,spec["shards"]):
            source = json.loads(trial.path_for(suite,tid).read_text())
            for arm,starts in spec["extra"].items():
                for start in starts:
                    path = OUT/f"{suite}_{tid}_{start}_{arm}.json"
                    if path.exists():
                        continue
                    entry = source["episodes"][trial.BLIND.index(start)]
                    seed = entry["seed"]
                    state = np.asarray(entry["state"])
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    env,states,language = trial.scene(suite,tid)
                    try:
                        if (language!=source["language"] or (language in bank)!=(tid not in trial.HOLDOUT[suite])
                                or any(trial.state_hash(s)==entry["sha"] for s in states)):
                            raise ValueError("Wrong reset, template or instruction")
                        args = env,state,language,suite,tid,start
                        if arm=="v37":
                            row = trial.run(*args,arm,bank,visual,detector,model,network,None,seed)
                        else:
                            row = fusion(*args,bank,visual,detector,model,seed)
                    finally:
                        env.close()
                    if row["state"]!=entry["sha"]:
                        raise ValueError("Mismatched reset")
                    row.update(lock=digest(LOCK),device=str(lab.device),mujoco=mujoco.__version__)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
                    tmp.replace(path)
                    print("completed",path.name,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
