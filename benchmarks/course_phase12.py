"""Compile a bounded retrieval skill from failure checkpoints and run a fresh curriculum."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase11 import models
from rua.contact_horizon import LiftHorizon
from rua.stack_task import run_stack

DATA=ROOT/"benchmarks/results/phase12"


def compile_course(rows,start):
    # Only the non-replanning arm supplies failures. Never inspect the competing outcomes.
    records=[r for r in rows if r["policy"]=="prediction_only"]
    seen={r["seed"] for r in records}
    if not records or len(seen)!=len(records):
        raise ValueError("Expected distinct development scenes")
    failures=[]
    for r in records:
        if r["success"] or r["motion_authorized"] or r["settled"]:
            continue
        if (r["reason"]=="lost_grip" and r["completed"]==1 and
                [x["task"] for x in r["plan"]]==["uncover","retrieve"]):
            failures.append(r)
    histogram=Counter(r["selection"] for r in failures)
    if len(failures)<3 or set(histogram)!={0,1}:
        raise ValueError("Insufficient independent failure support")
    # Progress from preservation to failure reproduction and fail-closed controls.
    lessons=[]
    for fault in (None,"occlusion","drop","blind","neighbor"):
        for side in sorted(histogram,key=lambda s:(-histogram[s],s)):
            repeats=histogram[side] if fault=="drop" else 1
            for _ in range(repeats):
                seed=start+len(lessons)
                if not 0<=seed<1000000 or seed in seen or 510000<=seed<510192:
                    raise ValueError("Overlapping or invalid evaluation seed")
                lessons.append(dict(seed=seed,selection=side,fault=fault))
    return dict(evidence=[r["seed"] for r in failures],resume="retrieve",replans=1,lessons=lessons)


def execute(args):
    path,lesson,arm=args
    params=models()
    lift=LiftHorizon.load(path)
    if arm=="frozen":
        lift.skill["replans"]=0
    params["contact"]=lift
    r=run_stack(**lesson,**params)
    print(lesson["seed"],arm,r["reason"],r["settled"],flush=True)
    return dict(arm=arm,**{k:r[k] for k in ("seed","fault","selection","reason","steps",
                                           "success","settled","plan","completed","motion_authorized")})


def gate(course,results):
    wins=0
    retain=False
    if len(results)!=2*len(course["lessons"]):
        raise ValueError("Unexpected lesson count")
    for case in course["lessons"]:
        pair = [r for r in results if all(r[k]==v for k,v in case.items())]
        if len(pair)!=2 or {r["arm"] for r in pair}!={"frozen","candidate"}:
            raise ValueError("Incomplete or duplicate lesson")
        a,b=sorted(pair,key=lambda r:r["arm"],reverse=True)
        if any(r["motion_authorized"] or (r["success"] and not r["settled"]) for r in pair):
            return "reject"
        if case["fault"] in ("blind","neighbor"):
            if any(r["success"] or r["reason"]!=("incomplete_view" if case["fault"]=="blind"
                                                  else "neighbor_changed") for r in pair):
                return "reject"
        elif not b["success"]:
            if a["success"]:
                return "reject"
            retain=True
        elif case["fault"]=="drop":
            if [e["task"] for e in b["plan"]]!=["uncover","retrieve","resume_retrieval","verified"]:
                return "reject"
            wins+=int(not a["success"])
        elif not a["success"] or b["steps"]>1.05*a["steps"]:
            retain=True
    return "candidate" if wins>=3 and not retain else "retain"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--start",type=int,default=620000)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--failures",type=Path,default=DATA/"paired.json")
    args=p.parse_args()
    course=compile_course(json.loads(args.failures.read_text()),args.start)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"course.json").write_text(json.dumps(course,indent=2))
    candidate=LiftHorizon.load(DATA/"fit/lift.json")
    candidate.skill.update(replans=course["replans"],resume=course["resume"],evidence=course["evidence"])
    path=args.out/"candidate.json"
    candidate.save(path)
    jobs=[(path,c,arm) for c in course["lessons"] for arm in ("frozen","candidate")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=list(pool.map(execute,jobs))
    report=dict(decision=gate(course,rows),results=rows)
    (args.out/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False))
