"""Evaluate open-loop five-step object paths without access to intermediate observations."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.object_world import DT, ObjectWorld
from rua.object_replay import ReplayStore, QuantileBuffer


def audit(store,model,calibrate=False):
    scores = [QuantileBuffer(t) for t in range(5)]
    totals = np.zeros((5,5))
    for _,shard in store.shards("calibration" if calibrate else "test"):
        # The collector resets every ten steps. Neither window crosses a reset.
        if len(shard)%10:
            raise ValueError("Incomplete physics episode")
        for start in range(0,len(shard),500):
            windows = shard[start:start+500].reshape(-1,5,4,11)
            state = windows[:,0,:,:8].astype(float)
            origin = state[:,:,:3].copy()
            velocity = state[:,:,3:6].copy()
            variance = np.zeros(origin.shape[:2])
            for t in range(5):
                pos,radius,_ = model.predict(state)
                target = windows[:,t,:,8:]
                error = np.linalg.norm(pos-target,axis=2)
                variance += radius**2
                if calibrate:
                    scores[t].add(error/np.sqrt(variance))
                totals[t] += [error.size,(error**2).sum(),((origin-target)**2).sum(),
                              ((origin+velocity*DT*(t+1)-target)**2).sum(),(error**2<=variance*model.scales[t]**2).sum()]
                state[:,:,3:6] = (pos-state[:,:,:3])/DT
                state[:,:,:3] = pos
    if calibrate:
        return [max(1.,values.quantile()) for values in scores]
    return [dict(step=i+1,n=int(n),model_mm=1000*np.sqrt(e/n),static_mm=1000*np.sqrt(s/n),
                 velocity_mm=1000*np.sqrt(v/n),coverage=c/n) for i,(n,e,s,v,c) in enumerate(totals)]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("store")
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    results=audit(ReplayStore(a.store),ObjectWorld.load(a.checkpoint))
    with a.out.open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
    print(results)
