"""Matched v3.4 vs v3.5 placement study. Separate from the open-prompt study."""
import os
os.environ.setdefault("MUJOCO_GL","glfw")
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from benchmarks.collect_v32 import Lab
from benchmarks.data_v34 import scene, image, settle, state_hash, _parse_bddl_subgoals
from benchmarks.run_v34 import horizon
from jepa_lab.dataset import extract_proprio9
from jepa_lab.protocol_v33 import checkpoint, digest
from jepa_lab.protocol_v34 import BANK as ORIGINAL, SETTLE
from jepa_lab.protocol_v35 import SUITES, ROOT, BANK, CKPT
from jepa_lab.v33 import load
from jepa_lab.v34 import VisualGate, unpack
from jepa_lab.placement_v35 import Reference, PlacementServo, shared_scene

OUT = ROOT / "benchmarks/results/v35_paired"
POLICIES = {"v34": Reference, "v35": PlacementServo}
STARTS = {"standard": (38,47), "view": (38,), "yaw": (38,)}
# Dedicated stress subset. All have movable source objects.
PROBES = (("libero_spatial",0),("libero_spatial",1),("libero_object",0),
          ("libero_object",1),("libero_goal",2),("libero_goal",6),
          ("libero_10",0),("libero_10",1))


def manifest():
    files = [Path(__file__), ORIGINAL, BANK, CKPT, checkpoint(2)]
    files += [ROOT/f"jepa_lab/{x}.py" for x in (
        "placement_v35","v34","v35","spatial_v34","protocol_v35","v33","v32","v31",
        "dataset","models_v3","ground_v35","track_v35")]
    files += [ROOT/f"benchmarks/{x}.py" for x in (
        "data_v34","run_v34","collect_v32","official/jepa_mpc_policy")]
    return dict(files={f.name:digest(f) for f in files}, starts=STARTS, probes=PROBES,
                budgets={s:horizon(s) for s in SUITES},arms=list(POLICIES),post=10)


def perturb(env, condition):
    sim = env.sim
    if condition=="view":
        cam = sim.model.camera_name2id("agentview")
        sim.model.cam_pos[cam,0] += .025
    elif condition=="yaw":
        # Only the evaluator edits the starting pose. Both arms get the same
        # rotation before settling and never see labels or simulator handles.
        for i,(_,src,_) in enumerate(_parse_bddl_subgoals(env)):
            joint = env.env.objects_dict[src].joints[0]
            q = np.array(sim.data.get_joint_qpos(joint))
            turn = Rotation.from_euler("z", 15 if i%2==0 else -15, degrees=True)
            q[3:] = np.roll((turn*Rotation.from_quat(np.roll(q[3:],-1))).as_quat(),1)
            sim.data.set_joint_qpos(joint,q)
    sim.forward()


def run(env,state,language,suite,init,condition,bank,visual,cls):
    seed = 35000+init
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    perturb(env,condition)
    obs = settle(env)
    initial = image(env)
    settled = state_hash(np.r_[env.sim.data.qpos,env.sim.data.qvel])
    ctrl = cls(bank,language,"full",visual)
    ctrl.start(initial)
    trace = []
    for tick in range(SETTLE,horizon(suite)):
        rgb = image(env) if ctrl.need_image() else None
        dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128)) if ctrl.need_gate() else None
        p = extract_proprio9(obs)
        phase, slot = ctrl.phase,ctrl.slot
        act = ctrl.act(p,rgb,dual)
        if not np.isfinite(act).all() or np.max(np.abs(act))>1.00001:
            raise ValueError("Invalid action")
        if phase!=ctrl.phase or slot!=ctrl.slot:
            trace.append([tick,ctrl.slot,ctrl.phase])
        obs,_,done,_ = env.step(act)
        ok = bool(env.check_success())
        if ok or done:
            break
    post=[]
    if ok:
        for j in range(10):
            env.step(np.array([0,0,0 if j<5 else .25,0,0,0,-1.]))
            post.append(bool(env.check_success()))
    return dict(init=init,seed=seed,state=state_hash(state),settled=settled,
                rgb=state_hash(initial),steps=tick+1,success=ok,stable=ok and all(post),
                post=post,retries=ctrl.retries,releases=ctrl.releases,trace=trace,
                gates=dict(ctrl.gates),**{k:getattr(ctrl,k,0) for k in ("alignments","returns","brakes")})


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("suite",choices=(*SUITES,"seal","probes"))
    ap.add_argument("--start",type=int,choices=STARTS["standard"])
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    lock=OUT/"manifest.json"
    spec=json.dumps(manifest(),indent=2)+"\n"
    if args.suite=="seal":
        with lock.open("x") as f:
            f.write(spec)
        return
    if lock.read_text()!=spec:
        raise ValueError("Changed inputs")
    cv2.setNumThreads(1)
    lab=Lab()
    import mujoco
    visual=VisualGate(lab,load(2,lab))
    native,expanded=[unpack(torch.load(f,map_location="cpu",weights_only=True)) for f in (ORIGINAL,BANK)]
    jobs=([(s,i,c,38) for c in ("view","yaw") for s,i in PROBES] if args.suite=="probes" else
          [(args.suite,i,"standard",start) for start in STARTS["standard"]
           if args.start in (None,start) for i in range(10)])
    for suite,tid,condition,init in jobs:
        path=OUT/f"{suite}_{tid}_{init}_{condition}.json"
        if path.exists():
            if json.loads(path.read_text())["lock"]!=digest(lock):
                raise ValueError("Incompatible results")
            continue
        begin=time.monotonic()
        env,states,language=scene(suite,tid)
        try:
            chosen,kind=shared_scene(native,expanded,language)
            bank={language:chosen}
            rows={}
            original=env.sim.model.cam_pos.copy()
            for name,cls in POLICIES.items():
                env.sim.model.cam_pos[:]=original
                rows[name]=run(env,states[init],language,suite,init,condition,bank,visual,cls)
            for key in ("seed","init","state","settled","rgb"):
                if rows["v34"][key]!=rows["v35"][key]:
                    raise ValueError(f"Unmatched {key} for {path}")
            doc=dict(task=f"{suite}:{tid}",condition=condition,instruction=language,bank=kind,
                     lock=digest(lock),mujoco=mujoco.__version__,device=str(lab.device),results=rows)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False)+"\n")
            tmp.replace(path)
            print(path.stem,round(time.monotonic()-begin,1),flush=True)
        finally:
            env.close()


if __name__=="__main__":
    main()
