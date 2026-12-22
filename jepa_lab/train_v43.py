"""Fit a contextual bandit from matched alternative actions on training layouts."""
import json
import numpy as np
from .protocol_v43 import DATA,FOCUS,MINE,WEIGHTS
from .value_v43 import tables,estimate


def reward(run,j):
    persistence = np.mean([bool(v[j]) for v in run["checks"]])
    progress = 0. if run["distance"] is None else -.8*min(.5,run["distance"])
    return float(.25*run["first"]+.75*persistence-.0003*run["steps"]+progress)


def collect(streams):
    records = {k:[] for k in ("recover","skill","slip","insert")}
    excluded = 0
    for s,ids in FOCUS.items():
        for i in ids:
            p = DATA/f"{s}_{i}.json"
            episodes = json.loads((DATA/"mined"/p.name).read_text())
            source = json.loads(p.read_text())["episodes"]
            if [(e["sha"],e["stream"]) for e in episodes]!=[(e["sha"],e["stream"]) for e in source[:-1]]:
                raise ValueError("Unrecognized source")
            for ep in episodes:
                if ep["stream"] not in streams:
                    continue
                runs = ep["runs"]
                hold = runs["hold"]
                for x,tips in hold["samples"]:
                    records["slip"].append([x,int(max(tips[2:])>.03)])
                for mode in ("recover","skill"):
                    event = hold["events"].get(mode)
                    if not event:
                        continue
                    alt = runs[mode]
                    if alt["events"].get(mode)!=event:
                        excluded += 1
                        continue
                    _,j,_,x = event
                    name = "insert" if mode=="skill" and hold["distance"] is not None else mode
                    records[name].append([x,reward(alt,j)-reward(hold,j)])
    return records,excluded


if __name__=="__main__":
    records,excluded = collect(MINE[:-1])
    validation,dropped = collect(MINE[-1:])
    fitted = tables(records)
    stats = {}
    for name,rows in records.items():
        pairs = validation[name]
        errors = [(estimate(fitted[name],x)[0]-v)**2 for x,v in pairs]
        stats[name] = dict(train=len(rows),positive=sum(v>0 for x,v in rows),validation=len(pairs),
                           mse=float(np.mean(errors)) if errors else None,
                           zero=float(np.mean([v*v for x,v in pairs])) if pairs else None)
    WEIGHTS.write_text(json.dumps(dict(records=records,stats=stats,excluded=[excluded,dropped]),allow_nan=False))
    print(stats,excluded,dropped)
