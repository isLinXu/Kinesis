"""Paired stack tasks with a physical gripper interruption and visual negatives."""
from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase11 import models
from rua.stack_task import run_stack
from rua.contact_horizon import LiftHorizon
from rua.episode import replay


def trial(job):
    seed,col,fault,policy,runtime=job
    params=models()
    if policy in ("candidate","prediction_only"):
        params["contact"]=LiftHorizon.load(ROOT/"benchmarks/results/phase12/fit/lift.json")
        if policy=="prediction_only":
            params["contact"].skill["replans"]=0
    r=run_stack(seed,col,**params,fault=fault,runtime=runtime)
    print(seed,col,fault,policy,r["reason"],r["steps"],r["settled"],r["plan"],flush=True)
    if runtime:
        r["audit"]=replay(json.loads(json.dumps(r.pop("episode"),allow_nan=False)))["visual"]
    return dict(policy=policy,**{k:v for k,v in r.items() if k not in ("after","views","stages")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=5)
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--start",type=int,default=610000)
    p.add_argument("--audit",action="store_true")
    a=p.parse_args()
    jobs=[(a.start+i,i%2,(None,"drop","occlusion")[i%3],policy,False)
          for i in range(a.count) for policy in ("baseline","prediction_only","candidate")]
    if a.audit:
        jobs=[(a.start,0,f,"candidate",True) for f in (None,"drop","occlusion","blind","neighbor")]
    with ProcessPoolExecutor(a.workers) as pool:
        results=list(pool.map(trial,jobs))
    with a.out.open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
