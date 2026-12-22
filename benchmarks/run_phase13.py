"""Paired graph controller trials with the same sensors, models and physics."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase11 import models
from rua.contact_horizon import LiftHorizon
from rua.graph_task import run_graph


def trial(args):
    seed,side,fault,replans,runtime = args
    params = models()
    params["contact"] = LiftHorizon.load(ROOT/"benchmarks/results/phase12/course/candidate.json")
    r = run_graph(seed,side,**params,fault=fault,replans=replans,runtime=runtime)
    print(args,r["reason"],r["steps"],r["settled"],[(e["task"],e.get("via")) for e in r["plan"]],flush=True)
    return r


def evaluate(args):
    import json
    from rua.episode import replay
    from rua.task_graph import LIBRARY
    if args[0] in json.loads(LIBRARY.read_text())["sources"]:
        raise ValueError("demonstration overlap")
    r = trial(args)
    if args[-1]:
        r["audit"] = replay(json.loads(json.dumps(r.pop("episode"),allow_nan=False)))["visual"]
    return dict(replans=args[3],depth=1+args[0]%3,
                **{k:r[k] for k in ("seed","selection","fault","success","settled","reason",
                   "steps","completed","side_views","audit") if k in r},
                route=[e["via"] for e in r["plan"] if "via" in e])


if __name__=="__main__":
    import argparse
    import json
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--start",type=int,default=710010)
    p.add_argument("--workers",type=int,default=5)
    a = p.parse_args()
    jobs = [(a.start+i,i%2,f,n,False) for i in range(6)
            for f in (None,"drop","occlusion","double_drop")
            for n in ([1,2] if f=="double_drop" else [2])]
    if a.audit:
        jobs = [(710000,0,f,2,True) for f in (None,"double_drop","blind","neighbor","occlusion")]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(evaluate,jobs))
    with a.out.open("x") as out:
        json.dump(results,out,indent=2,allow_nan=False)
    for row in results:
        expected = row["fault"] not in ("blind","neighbor") and row["replans"]==2
        if row["success"]!=expected or row["settled"]!=expected:
            raise SystemExit(f"unexpected result {row}")
