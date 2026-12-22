"""Launch reliability and paired decisions, evaluated without refitting."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.train_phase12 import evaluate
from rua.contact_horizon import LiftHorizon, samples

DATA=ROOT/"benchmarks/results"


def launches(pairs):
    return [int(lost) for _,y,_,lost,first in samples(pairs) if first and (len(y)==5 or lost)]


def audit(model,pairs,prior):
    report = evaluate(model,pairs)
    truth = np.asarray(launches(pairs))
    report["constant_brier"] = float(np.mean((truth-prior)**2))
    report["constant_risk"] = prior
    choices = []
    for a,b in pairs:
        s = next(s for s in a["trace"] if s["stage"]=="lift")
        decision = model.choose(dict(pads=s["pads"],gripper=s["grip"],ee_vel=s["vel"]))
        action = a if decision["limit"]==.014 else b
        choices.append(dict(seed=a["seed"],normal=a["success"],gentle=b["success"],
                            selected=action["success"],choice=decision))
    report.update({name:sum(c[name] for c in choices) for name in ("normal","gentle","selected")})
    report["pairs"] = choices
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with gzip.open(DATA/"phase11/lifts.jsonl.gz","rt") as f:
        history = list(map(json.loads,f))
    with gzip.open(DATA/"phase12/fresh.jsonl.gz","rt") as f:
        fresh = list(map(json.loads,f))
    if len(fresh)!=96 or any(r["seed"]!=630000+i for i,pair in enumerate(fresh) for r in pair):
        raise ValueError("Unexpected confirmation partition")
    prior=float(np.mean(launches(history[:144])))
    model=LiftHorizon.load(DATA/"phase12/course/candidate.json")
    reports={k:audit(model,v,prior) for k,v in (("held",history[144:]),("fresh",fresh))}
    for key,r in reports.items():
        print(key,{k:v for k,v in r.items() if k not in ("pairs","horizons")},r["horizons"][-1])
    with a.out.open("x") as f:
        json.dump(reports,f,allow_nan=False,indent=2)
