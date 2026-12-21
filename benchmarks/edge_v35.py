"""Sealed boundary-only amendment. Preserve the original runner and its completed rows."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import run_v35
from jepa_lab import spatial_v34, v34
from jepa_lab.protocol_v33 import digest
from jepa_lab.protocol_v35 import SUITES, OUT

original = spatial_v34.register
lock = OUT/"edge_manifest.json"


def safe_register(rgb,anchor,camera):
    uv = anchor["uv"]
    lo = np.maximum(np.floor(uv.min(0)).astype(int)-20,0)
    hi = np.minimum(np.ceil(uv.max(0)).astype(int)+21,rgb.shape[1::-1])
    if any(np.any(hi-lo < patch.shape[1::-1]) for patch in anchor["patches"]):
        # Same training-only destination estimate as the coarse branch.
        return anchor["xyz"].mean(0)-[0.,0.,anchor["offset"]],0.
    return original(rgb,anchor,camera)


def amendment(seal=False):
    if run_v35.manifest()!=json.loads((OUT/"manifest.json").read_text()):
        raise ValueError("Original seal changed")
    hashes = {}
    for suite in SUITES:
        n = 72 if suite=="libero_10" else 80
        rows = json.loads((OUT/f"{suite}.json").read_text())["episodes"]
        if len(rows)<n or (seal and len(rows)!=n):
            raise ValueError("Incorrect boundary")
        if suite=="libero_10" and any((r["task"]=="libero_10:9")!=(j>=n)
                                      for j,r in enumerate(rows)):
            raise ValueError("Unexpected task")
        hashes[suite] = hashlib.sha256(json.dumps(rows[:n],sort_keys=True).encode()).hexdigest()
    return dict(base=digest(OUT/"manifest.json"),patch=digest(Path(__file__)),prefix=hashes,
                scope="libero_10:9, all eight episodes",reason="search smaller than template")


def verify():
    if amendment()!=json.loads(lock.read_text()):
        raise ValueError("Amendment mismatch")


if __name__=="__main__":
    if sys.argv[1:]==["seal"]:
        data = amendment(True)
        with lock.open("x") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    elif sys.argv[1:]==["resume"]:
        verify()
        spatial_v34.register = v34.register = safe_register
        sys.argv[1:] = ["blind","--suites","libero_10"]
        run_v35.main()
    else:
        raise SystemExit("Expected seal or resume")
