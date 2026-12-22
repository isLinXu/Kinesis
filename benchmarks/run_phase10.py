"""Compare the baseline to risk MPC and audit held object predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_pick import run_scene
from rua.transition_bank import TransitionBank
from rua.object_world import ObjectWorld
from rua.episode import replay

RESULTS = ROOT/"benchmarks/results"


def check(job):
    seed,selection,fault,mode,runtime = job
    mono = mode=="risk_mono"
    if mono:
        mode="risk"
    w = TransitionBank.load(RESULTS/"phase9/next/bank.json").weights()
    world = ObjectWorld.load(RESULTS/"phase10/calibrated/world.json")
    r,samples = run_scene(seed,selection,mode=mode,weights=w,world=world,evaluate=True,
                          runtime=runtime,multiview=not mono,clutter=True,fault=fault)
    summary = {k:v for k,v in r.items() if k not in ("views","stages","episode","after","explorations")}
    accel = [np.linalg.norm(s["actual"]-np.array(s["robot"]["ee_vel"])*.04)/.04**2
             for s in samples if s["robot"]["held_object"]]
    summary["peak_held_acceleration"] = float(max(accel,default=0))
    if mono:
        summary["mode"]="risk_mono"
    if runtime:
        summary["audit"] = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    if mode=="risk" and samples:
        estimates = np.array([s["objects"][0] for s in samples])
        actual = np.array([s["truth"] for s in samples])
        errors = np.linalg.norm(estimates[:,:,:3]-actual,axis=2)
        held = np.array([s["robot"]["held_object"] for s in samples])
        for name,mask in (("all",np.ones_like(errors,bool)),("held",held[:,None]&(np.arange(4)==selection))):
            if mask.any():
                summary[name] = dict(n=int(mask.sum()),rmse_mm=float(np.sqrt(np.mean(errors[mask]**2))*1000),
                                     coverage=float(np.mean(errors[mask]<=estimates[:,:,3][mask])))
    print(seed,mode,fault,summary["reason"],summary["steps"],summary["side_recoveries"],
          summary["risk_changes"],summary.get("held"),flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--faults",action="store_true")
    p.add_argument("--start",type=int,default=420000)
    p.add_argument("--size",type=int,default=16)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    if a.faults:
        cases = [(876,0,f,"risk",True) for f in ("late_shift","primary_loss","hide","jump","neighbor","slip","blind_end")]
    else:
        cases = [(a.start+i,i%4,(None,"shift","late_shift","primary_loss")[(i+i//4)%4],mode,False)
                 for i in range(a.size) for mode in ("mpc","risk_mono","risk")]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(check,cases))
    if a.faults:
        reasons = ["verified","verified","missing_instance","moved_too_far","neighbor_changed","lost_grip","placement_unverified"]
        if [r["reason"] for r in rows]!=reasons:
            raise ValueError("Unexpected negative control")
    with a.out.open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
