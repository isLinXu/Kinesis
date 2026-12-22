"""Append only the third official test shard, rejecting exact frame reuse."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.demo_cache26 import digest,episode
from benchmarks.taco_records import records,unpack


def fingerprints(a):
    for state,act,rgb,wrist in zip(*(a[k] for k in ("robot_obs","actions","rgb_static","rgb_gripper"))):
        yield hashlib.sha256(state.tobytes()+act.tobytes()).digest()
        yield hashlib.sha256(rgb.tobytes()+wrist.tobytes()).digest()


def collect(file,cache,out):
    index = json.loads((Path(__file__).resolve().parent/"results/phase26/index.json").read_text())
    name = "test.tfrecord-00002-of-00064"
    index["sha256"][name] = digest(file)
    seen = set()
    for row in index["episodes"]:
        with episode(cache,row) as a:
            seen.update(fingerprints(a))
    for i,r in enumerate(records(file)):
        a = unpack(r)
        ids = set(fingerprints(a))
        if seen & ids:
            raise ValueError("overlap")
        seen.update(ids)
        key = "test-2-"+str(i)
        path = cache/(key+".npz")
        np.savez(path,**a)
        index["episodes"].append(dict(key=key,file=name,split="test",record=i,steps=len(a["step"]),
                                      raw=len(r["steps/is_last"]),keep=True,cohort="fresh",sha256=digest(path)))
    if len(index["episodes"])!=37:
        raise ValueError("incomplete shard")
    (out/"index.json").write_text(json.dumps(index,indent=2))


if __name__=="__main__":
    collect(*map(Path,sys.argv[1:]))
