"""Four controllers, fresh environments and matched seeds. No outcomes in progress logs."""
import json
import random
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from benchmarks import run_v36 as old
from jepa_lab import placement_v35
from jepa_lab.protocol_v34 import BANK as NATIVE
from jepa_lab.protocol_v33 import digest

base = old.base
OUT = old.OUT.with_name("v36_paired")
STARTS = (35,36)
ARMS = ("placement","open","learned","fusion")
SUITES = old.SUITES
LOCK = OUT/"manifest.json"
ADD = OUT/"candidate.json"


def plan():
    if old.manifest()!=json.loads((old.OUT/"manifest.json").read_text()):
        raise ValueError("Original v3.6 seal mismatch")
    files = [Path(__file__), NATIVE, Path(placement_v35.__file__), Path(old.__file__),
             old.OUT/"manifest.json",old.ROOT/"benchmarks/data_v34.py",
             old.ROOT/"benchmarks/data_v35.py",old.ROOT/"benchmarks/run_v34.py"]
    return dict(starts=list(STARTS),arms=list(ARMS),budgets={s:old.horizon(s) for s in SUITES},
                holdout={s:list(t) for s,t in old.HOLDOUT.items()},seed=36000,settle=10,
                probe="open 5 then lift 5, all steps required",primary="first success",
                files={f.name:digest(f) for f in files})


def seal(path,data):
    with path.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")


def rollout(env,state,language,suite,start,arm,ctrl):
    seed = 36000+start
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    obs = old.settle(env)
    initial = base.views(env,"full",None)
    hashes = dict(state=old.state_hash(state),rgb=old.state_hash(initial),
                  settled=old.state_hash(np.r_[env.sim.data.qpos,env.sim.data.qvel]))
    single = arm=="placement"
    if single:
        ctrl.start(initial[0])
    else:
        ctrl.start_views(initial)
    # Only the scorer touches simulator objects. Record distances at phase changes.
    goals = old._parse_bddl_subgoals(env)
    def distances():
        return [round(float(np.linalg.norm(g["center"][:2]-g["dest"][:2])*1000),1)
                for g in (old.geometry(env,x) for x in goals)]
    trace = []
    post = []
    for tick in range(10,old.horizon(suite)):
        dual = ((old.image(env,size=128),old.image(env,"robot0_eye_in_hand",128))
                if ctrl.need_gate() else None)
        p = old.extract_proprio9(obs)
        prev = (ctrl.slot,ctrl.phase)
        if single:
            act = ctrl.act(p,old.image(env) if ctrl.need_image() else None,dual)
        else:
            act = ctrl.control(p,base.views(env,"full",None) if ctrl.needs_views() else None,dual)
        if not np.isfinite(act).all() or np.abs(act).max()>1.00001:
            raise ValueError("Invalid action")
        obs,_,done,_ = env.step(act)
        if prev!=(ctrl.slot,ctrl.phase):
            trace.append([tick,ctrl.slot,ctrl.phase,distances()])
        success = bool(env.check_success())
        if success or done:
            break
    if success:
        for k in range(10):
            env.step(np.array([0,0,0 if k<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
    return dict(**hashes,seed=seed,instruction=language,arm=arm,init=start,
                steps=tick+1,success=success,stable=success and all(post),post=post,
                retries=ctrl.retries,trace=trace,counts=getattr(ctrl,"counts",{}),
                end_mm=distances(),slots=len(ctrl.initial))


@torch.no_grad()
def main():
    import mujoco
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1]
    if mode=="seal":
        seal(LOCK,plan())
        return
    if plan()!=json.loads(LOCK.read_text()):
        raise ValueError("Changed protocol")
    if mode in ("freeze","fusion"):
        from jepa_lab.fusion_v36 import FusionServo
        extra = dict(lock=digest(LOCK),code=digest(old.ROOT/"jepa_lab/fusion_v36.py"))
        if mode=="freeze":
            seal(ADD,extra)
            return
        if extra!=json.loads(ADD.read_text()):
            raise ValueError("Candidate changed")
    elif mode!="baseline":
        raise ValueError(mode)
    suite = sys.argv[2]
    assert suite in SUITES
    old.spatial_v34.register = old.v34.register = placement_v35.register = old.safe_register
    cv2.setNumThreads(1)
    lab = base.Lab()
    visual = base.VisualGate(lab,base.load(2,lab))
    grounder = base.Grounder()
    bank = base.unpack(torch.load(old.BANK,weights_only=True))
    native = base.unpack(torch.load(NATIVE,map_location="cpu",weights_only=True))
    model = old.Predictor(old.MODEL)
    for tid in range(10):
        for start in STARTS:
            for arm in (ARMS[:3] if mode=="baseline" else ARMS[3:]):
                path = OUT/f"{suite}_{tid}_{start}_{arm}.json"
                if path.exists():
                    continue
                random.seed(36000+start)
                np.random.seed(36000+start)
                torch.manual_seed(36000+start)
                env,states,language = old.scene(suite,tid)
                try:
                    if (language in bank)!=(tid not in old.HOLDOUT[suite]):
                        raise ValueError("Wrong template split")
                    hashes = [old.state_hash(s) for s in states]
                    if hashes.count(hashes[start])!=1:
                        raise ValueError("Repeated state")
                    if arm=="placement":
                        scene,_ = placement_v35.shared_scene(native,bank,language)
                        ctrl = placement_v35.PlacementServo({language:scene},language,"full",visual)
                    elif arm=="open":
                        ctrl = base.OpenServo(bank,language,"full",visual,grounder)
                    else:
                        cls = old.LearnedServo if arm=="learned" else FusionServo
                        ctrl = cls(bank,language,"full",visual,grounder,model)
                    row = rollout(env,states[start],language,suite,start,arm,ctrl)
                finally:
                    env.close()
                row.update(task=f"{suite}:{tid}",known=language in bank,lock=digest(LOCK),
                           candidate=digest(ADD) if arm=="fusion" else None,
                           device=str(lab.device),mujoco=mujoco.__version__)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
                tmp.replace(path)
                print("completed",path.stem,flush=True)


if __name__=="__main__":
    main()
