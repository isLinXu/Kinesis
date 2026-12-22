"""Read-only recording checks against a known synthetic clock replay."""
from pathlib import Path
import sys
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.capture_phase27 import packets
from benchmarks.demo_cache26 import digest
from rua.passive_capture import record
from rua.capture_review import inspect


def evaluate(out):
    path = out/"sample.npz"
    record(map(json.dumps,packets()),path)
    meta = next(packets())
    profile = {k:meta[k] for k in ("robot","camera","clock_id","shape","K","depth_unit_m",
                                  "state_convention","action_convention")}
    profile.update(sha256=digest(path),min_frames=100,min_depth=.95,min_coverage=.88,max_gap_ns=100000000,
                   state_bounds=[[-1,1]]*7,action_bounds=[[-1,1]]*7)
    (out/"example.json").write_text(json.dumps(profile,indent=2))
    result = dict(normal=inspect(path,profile),
                  strict=inspect(path,dict(profile,min_coverage=.98,max_gap_ns=40000000)),
                  range=inspect(path,dict(profile,action_bounds=[[-.05,.05]]*7)))
    (out/"acceptance.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
