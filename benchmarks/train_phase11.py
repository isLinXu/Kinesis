"""Fit on paired contact trials and compare policies on untouched pairs."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.contact_world import dataset, train


def fit(src,out,count):
    with gzip.open(src,"rt") as f:
        pairs = [json.loads(line) for line in f]
    if not 24<=count<len(pairs) or len({p[0]["seed"] for p in pairs})!=len(pairs):
        raise ValueError("Invalid or overlapping splits")
    model = train(pairs[:count])
    held = pairs[count:]
    records,x,y = dataset(held)
    yhat = x@model.coeff
    rmse = lambda e:float(np.sqrt(np.mean(e**2)))
    observations = [s for pair in held for r in pair for s in r["trace"] if s["stage"]=="lift"]
    force = np.array([sum(p[0] for p in s["pads"]) for s in observations])
    report = dict(training=count,training_failures=model.loss.sum(axis=0).tolist(),
                  test=len(held),lift_steps=len(x),rigid_mm=1000*rmse(y[:,0]),
                  model_mm=1000*rmse(np.clip(yhat[:,0],-.005,.005)-y[:,0]),
                  previous_n=rmse(force-y[:,1]),model_n=rmse(np.clip(yhat[:,1],0,60)-y[:,1]),rows=[])
    for a,b in held:
        lift = next((s for s in a["trace"] if s["stage"]=="lift"),None)
        if lift is None:
            raise ValueError("No launch")
        choice = model.choose(dict(pads=lift["pads"],gripper=lift["grip"]))
        report["rows"].append(dict(seed=a["seed"],normal=a["success"],gentle=b["success"],
            policy=(a if choice["limit"]==.014 else b)["success"],choice=choice))
    for name in ("normal","gentle","policy"):
        report[name] = sum(r[name] for r in report["rows"])
    prior = model.loss.mean(axis=0)
    report["brier"] = float(np.mean([(r["choice"][k]-(not r[k]))**2
                                      for r in report["rows"] for k in ("normal","gentle")]))
    report["constant_brier"] = float(np.mean([(prior[i]-(not r[k]))**2
                                      for r in report["rows"] for i,k in enumerate(("normal","gentle"))]))
    print({k:v for k,v in report.items() if k!="rows"})
    out.mkdir(parents=True,exist_ok=False)
    model.save(out/"contact.json")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=int,default=144)
    fit(**vars(p.parse_args()))
