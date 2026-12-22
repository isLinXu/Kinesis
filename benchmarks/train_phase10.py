"""Replay shards, fit, calibrate, then evaluate on unseen scene seeds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.object_replay import ReplayStore
from benchmarks.audit_phase10 import audit
from rua.object_world import DT, REGIMES, fit


def train(root,out):
    store = ReplayStore(root)
    model,counts = fit(store)
    scales = audit(store,model,calibrate=True)
    totals = np.zeros((4,6))
    for seed,b in store.batches("test"):
        mean,radius,mode = model.predict(b)
        err = np.linalg.norm(mean-b[...,8:],axis=2)
        delta = b[...,8:]-b[...,:3]
        for i in range(4):
            mask = mode==i
            totals[i] += [mask.sum(),(err[mask]**2).sum(),(delta[mask]**2).sum(),
                          ((delta[mask]-b[...,3:6][mask]*DT)**2).sum(),
                          (err[mask]<=radius[mask]).sum(),radius[mask].sum()]
    if totals[:,0].min()<1:
        raise ValueError("Missing test regime")
    metrics = {}
    for name,(n,e,s,v,c,r) in zip((*REGIMES,"all"),[*totals,totals.sum(axis=0)]):
        metrics[name] = dict(n=int(n),model_mm=1000*np.sqrt(e/n),static_mm=1000*np.sqrt(s/n),
                             velocity_mm=1000*np.sqrt(v/n),coverage=c/n,radius_mm=1000*r/n)
    report = dict(train=counts,test=metrics,splits={s:{i:len(b)*4 for i,b in store.shards(s)}
                  for s in ("train","calibration","test")})
    out.mkdir(parents=True,exist_ok=False)
    (out/"world.json").write_text(json.dumps(dict(schema="object4-40ms-v2",scales=scales,
        weights=model.w.tolist(),radii=model.radii.tolist()),allow_nan=False))
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("out",type=Path)
    train(**vars(p.parse_args()))
