"""Mine bounded skill parameters and fit lift models using training pairs only."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.contact_horizon import fit, samples, sigmoid


def curriculum(pairs):
    seen = set()
    queue = []
    wins = {speed:0 for speed in (.014,.007)}
    for a,b in pairs:
        if (a["seed"]!=b["seed"] or a["seed"] in seen or a["target"]!=b["target"]
                or (a["speed"],b["speed"])!=(.014,.007)):
            raise ValueError("Unpaired or repeated scene")
        seen.add(a["seed"])
        for failed,alternative in ((a,b),(b,a)):
            if failed["success"]:
                continue
            steps = [s for s in failed["trace"] if s["stage"]=="lift"]
            remedy = alternative["speed"] if alternative["success"] else None
            if remedy:
                wins[remedy]+=1
            queue.append(dict(seed=a["seed"],target=a["target"],failed=failed["speed"],
                              event="launch" if len(steps)<=1 else "transport",
                              alternative=remedy,priority=1 if remedy else 2))
    if not queue:
        raise ValueError("No failure support")
    queue.sort(key=lambda r:(-r["priority"],r["seed"]))
    skill = dict(limit=max(wins,key=wins.get),replans=int(sum(wins.values())>=3))
    return dict(queue=queue,wins=wins,skill=skill)


def evaluate(model,pairs):
    data = list(samples(pairs))
    report = []
    for h in range(5):
        rows = [(x[h],y[h],force) for x,y,force,*_ in data if len(y)>h]
        x,y,f = map(np.asarray,zip(*rows))
        pred = x@model.coeff[h]
        rmse = lambda d:float(np.sqrt(np.mean(d*d)))
        report.append(dict(step=h+1,n=len(x),rigid_mm=1000*rmse(y[:,0]),
            relative_mm=1000*rmse(pred[:,0].clip(-.012,.012)-y[:,0]),
            previous_n=rmse(f-y[:,1]),force_n=rmse(pred[:,1].clip(0,60)-y[:,1])))
    launch = [(sigmoid(x[0,:17]@model.risk),lost) for x,y,_,lost,first in data
              if first and (len(y)==5 or lost)]
    return dict(horizons=report,launches=len(launch),lost=sum(int(y) for _,y in launch),
                brier=float(np.mean([(p-y)**2 for p,y in launch])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,default=ROOT/"benchmarks/results/phase11/lifts.jsonl.gz")
    a=p.parse_args()
    with gzip.open(a.data,"rt") as f:
        pairs=[json.loads(line) for line in f]
    if len(pairs)!=192 or any(r["seed"]!=510000+i for i,pair in enumerate(pairs) for r in pair):
        raise ValueError("Unexpected split")
    train = pairs[:144]
    course = curriculum(train)
    model = fit(train,course["skill"])
    report = evaluate(model,pairs[144:])
    a.out.mkdir(parents=True,exist_ok=False)
    model.save(a.out/"lift.json")
    for key,value in (("curriculum",course),("report",report)):
        (a.out/(key+".json")).write_text(json.dumps(value,indent=2,allow_nan=False))
    print(report)
