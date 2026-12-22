"""Transfer evaluation in offset tabletop arrangements."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase11 import models
from rua.contact_horizon import LiftHorizon
from rua.spatial_task import run_spatial
from rua.episode import replay


def trial(args):
    seed,side,fault,skill,goals = args
    params = models()
    params["contact"] = LiftHorizon.load(ROOT/"benchmarks/results/phase12/course/candidate.json")
    r = run_spatial(seed,side,**params,fault=fault,skill=skill,goals=goals,runtime=True)
    print(args,r["reason"],r["steps"],r["settled"],[(e.get("name"),e.get("changed")) for e in r["plan"]],flush=True)
    return r


def evaluate(args,demos=None):
    r = trial(args)
    audit = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    if demos and audit["verified"] and audit["settled"]:
        with (demos/f"{r['seed']}-{r['skill']}.json").open("x") as f:
            json.dump(r["episode"],f,allow_nan=False)
    return dict(audit=audit,**{k:r[k] for k in ("seed","skill","goals","fault","success","settled",
                "reason","steps","replans","completed","selection","plan","motion_authorized")})


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--demos",type=Path)
    parser.add_argument("--start",type=int)
    a = parser.parse_args()
    if a.demos:
        if not a.train:
            parser.error("holdout episodes must stay separate")
        a.demos.mkdir()
    start = a.start if a.start is not None else (810000 if a.train else 820000)
    if a.train:
        jobs = [(start+i,i%2,None,skill,None) for i in range(4) for skill in ("aligned","overlap")]
    else:
        jobs = [(start+i,i%2,f,None,None if i<2 else [["R1","left","L1"],["L0","far","R0"]])
                for i in range(4) for f in (None,"shift","occlusion","blind")]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(evaluate,jobs,[a.demos]*len(jobs)))
    with a.out.open("x") as out:
        json.dump(results,out,allow_nan=False,indent=2)
