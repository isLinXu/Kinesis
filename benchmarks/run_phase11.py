"""Paired end-to-end RGB-D and contact evaluation on six-body scenes."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.contact_world import ContactModel
from rua.episode import replay
from rua.object_world import ObjectWorld
from rua.transition_bank import TransitionBank
from rua.visual_pick import run_scene


def models():
    d=ROOT/"benchmarks/results"
    return dict(weights=TransitionBank.load(d/"phase9/next/bank.json").weights(),
                world=ObjectWorld.load(d/"phase10/calibrated/world.json"),
                contact=ContactModel.load(d/"phase11/fit/contact.json"))


def case(args):
    seed,selection,mode,fault,runtime = args
    params = models()
    if seed in {r["seed"] for r in params["contact"].records}:
        raise ValueError("Overlap with training")
    result,steps = run_scene(seed,selection,mode=mode,dense=True,runtime=runtime,
                            evaluate=True,fault=fault,**params)
    row = {k:v for k,v in result.items() if k not in ("views","stages","episode","after","explorations")}
    if runtime:
        row["audit"] = replay(json.loads(json.dumps(result["episode"],allow_nan=False)))["visual"]
    row["peak_n"] = max((s["robot"]["grip_force"] for s in steps),default=0)
    lift = [i for i,s in enumerate(steps) if "interaction" in s and 0<i<len(steps)-1]
    if lift:
        diff = [steps[i]["truth"][selection][2]-steps[i-1]["truth"][selection][2]-steps[i]["actual"][2] for i in lift]
        actual = [steps[i+1]["robot"]["grip_force"] for i in lift]
        row["interaction"] = dict(n=len(lift),rigid_sse=float(np.sum(np.square(diff))),
            relative_sse=float(np.sum(np.square(np.array(diff)-[steps[i]["interaction"]["relative_z"] for i in lift]))),
            previous_sse=float(np.sum(np.square(np.array(actual)-[steps[i]["robot"]["grip_force"] for i in lift]))),
            force_sse=float(np.sum(np.square(np.array(actual)-[steps[i]["interaction"]["force"] for i in lift]))))
    print(seed,selection,mode,fault,row["reason"],row["steps"],(row["lift_choice"] or {}).get("limit"),flush=True)
    return row


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--start",type=int,default=530000)
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--controls",action="store_true")
    p.add_argument("--recovery",action="store_true")
    a=p.parse_args()
    jobs=[(a.start+i,i%6,m,(None,"shift","late_shift","primary_loss")[(i//6+i)%4],False)
          for i in range(a.count) for m in ("risk","contact")]
    if a.recovery:
        jobs=[(a.start+i,i%6,m,"early_open",True)
              for i in range(a.count) for m in ("risk","contact")]
    elif a.controls:
        jobs=[(a.start,0,"contact",fault,True) for fault in
              ("late_shift","primary_loss","hide","jump","neighbor","slip","blind_end")]
    with ProcessPoolExecutor(a.workers) as pool:
        rows=list(pool.map(case,jobs))
    with a.out.open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
