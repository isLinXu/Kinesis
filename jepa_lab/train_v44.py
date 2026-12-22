"""Fit conditional recovery advantage on exact, first-alarm pairs."""
import json
import numpy as np
from .protocol_v44 import WEIGHTS,DATA,MINE,FOCUS
from .train_v43 import reward
from .lifecycle_v44 import gain,approve


def collect(streams,folder="mined"):
    records = []
    sources = []
    for s,ids in FOCUS.items():
        for i in ids:
            path = DATA/f"{s}_{i}.json"
            rows = json.loads((DATA/folder/path.name).read_text())
            original = json.loads(path.read_text())["episodes"][:-1]
            if folder=="extra":
                original = [e for e in original if e["stream"] in streams]
            if [(r["stream"],r["sha"]) for r in rows]!=[(e["stream"],e["sha"]) for e in original]:
                raise ValueError("Unexpected training origin")
            for r in rows:
                if r["stream"] not in streams or not r["hold"]["event"]:
                    continue
                h,a = r["hold"],r["recover"]
                if h["event"]!=a["event"]:
                    raise ValueError(f"Pair mismatch {path.name} {r['stream']}")
                _,tick,j,phase,x,_ = h["event"]
                # Avoid assigning a subsequent disturbance to an earlier alarm.
                if h["trigger"]!=a["trigger"] or (h["trigger"] is not None and tick<=h["trigger"]):
                    continue
                if folder=="extra" and h["trigger"] is None:
                    continue
                records.append((x,reward(a,j)-reward(h,j)))
                sources.append([s,i,r["stream"],folder,phase])
    return records,sources


def table(records):
    return np.array([x for x,y in records]),np.array([y for x,y in records])


def load44():
    return table(json.loads(WEIGHTS.read_text())["records"])


if __name__=="__main__":
    train,sources = collect(MINE[:-1])
    extra,extra_sources = collect((480,481,484),"extra")
    train.extend(extra)
    sources.extend(extra_sources)
    valid,held = collect(MINE[-1:])
    if not train or not valid:
        raise ValueError("Missing alarm pairs")
    model = table(train)
    pred = [gain(model,x) for x,_ in valid]
    y = table(valid)[1]
    stats = dict(train=len(train),validation=len(valid),positive=int(sum(model[1]>0)),
                 lift=sum(s[-1]=="lift" for s in sources),
                 unforced=sum(s[2] in (480,481) and s[3]=="mined" for s in sources),
                 mse=float(np.mean((y-np.array(pred)[:,0])**2)),zero=float(np.mean(y*y)),
                 accepted=sum(approve(*v) for v in pred))
    WEIGHTS.write_text(json.dumps(dict(records=train,sources=sources,stats=stats),allow_nan=False))
    print(stats)
