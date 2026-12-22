"""Generate independent accepted layouts and isolate training, dev and test."""
from pathlib import Path
import sys
import json
import numpy as np
import random

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v38 import sample,scene
from jepa_lab import protocol_v45 as old
from jepa_lab.protocol_v46 import SUITES,STARTS,DATA,MINE,DEV,BLIND,FOCUS


def prior(name):
    from benchmarks.data_v45 import prior as earlier
    yield from earlier(name)
    for path in (old.DATA/name,old.STARTS/name,old.DATA/"natural"/("source_"+name)):
        if path.exists():
            for row in json.loads(path.read_text())["episodes"]:
                yield row["state"]


def main(shard):
    DATA.mkdir(parents=True,exist_ok=True)
    STARTS.mkdir(parents=True,exist_ok=True)
    jobs = [(s,t) for s in SUITES for t in range(10)]
    jobs.sort(key=lambda v:v[1] not in FOCUS.get(v[0],()))
    for s,t in jobs[shard::4]:
        name = f"{s}_{t}.json"
        if (STARTS/name).exists():
            continue
        np.random.seed(4600)
        random.seed(4600)
        env,pool,lang = scene(s,t)
        try:
            exclude = list(prior(name))
            for directory,streams in [(DATA,(*MINE,DEV) if t in FOCUS.get(s,()) else ()),
                                      (STARTS,BLIND)]:
                if not streams:
                    continue
                records = []
                for stream in streams:
                    rec,_ = sample(env,pool,stream,s,t,exclude)
                    exclude.append(rec["state"])
                    records.append(rec)
                path = directory/name
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(language=lang,episodes=records,nq=int(env.sim.model.nq)),
                                          allow_nan=False))
                tmp.replace(path)
            print("progress",s,t)
        finally:
            env.close()


if __name__=="__main__":
    main(int(sys.argv[1]))
