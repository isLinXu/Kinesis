"""Missing clean controls for v3.9. Read frozen resets, never the ongoing outcome files."""
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

from benchmarks import run_v38 as trial
from benchmarks.paired_v38 import fusion
from benchmarks import run_v39 as current
from jepa_lab.protocol_v33 import digest

OUT = current.OUT.with_name("v39_paired")
LOCK = OUT/"manifest.json"
ROOT = trial.ROOT


def protocol():
    parent = current.OUT/"manifest.json"
    if current.manifest()!=json.loads(parent.read_text()):
        raise ValueError("Original protocol changed")
    code = digest(ROOT/"jepa_lab/fusion_v36.py")
    if code!=json.loads((OUT.parent/"v36_paired/candidate.json").read_text())["code"]:
        raise ValueError("FusionServo changed")
    return dict(parent=digest(parent),driver=digest(Path(__file__)),fusion=code,
                helper=digest(ROOT/"benchmarks/paired_v38.py"),
                extra={a:list(current.BLIND) for a in ("fusion","v38")},shards=2)


@torch.no_grad()
def main(arg):
    import mujoco
    spec = protocol()
    OUT.mkdir(exist_ok=True)
    if arg=="seal":
        with LOCK.open("x") as f:
            f.write(json.dumps(spec,indent=2)+"\n")
        return
    shard = int(arg)
    if shard not in range(spec["shards"]) or spec!=json.loads(LOCK.read_text()):
        raise ValueError("Invalid shard or changed inputs")
    trial.spatial_v34.register = trial.v34.register = trial.safe_register
    lab = trial.base.Lab()
    trial.cv2.setNumThreads(1)
    visual = trial.base.VisualGate(lab,trial.base.load(2,lab))
    detector = trial.base.Grounder()
    bank = trial.base.unpack(torch.load(trial.BANK,weights_only=True))
    model = trial.Predictor(trial.MODEL)
    network = trial.load(2)
    learned = trial.load38()
    for suite in current.SUITES:
        for tid in range(shard,10,spec["shards"]):
            source = json.loads(current.path_for(suite,tid).read_text())
            for arm,starts in spec["extra"].items():
                for start in starts:
                    path = OUT/f"{suite}_{tid}_{start}_{arm}.json"
                    if path.exists():
                        continue
                    entry = source["episodes"][current.BLIND.index(start)]
                    seed = entry["seed"]
                    state = np.asarray(entry["state"])
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    env,states,language = trial.scene(suite,tid)
                    try:
                        if (language!=source["language"] or (language in bank)!=(tid not in trial.HOLDOUT[suite])
                                or any(trial.state_hash(s)==entry["sha"] for s in states)):
                            raise ValueError("Wrong reset, template or instruction")
                        args = env,state,language,suite,tid,start
                        if arm=="v38":
                            row = trial.run(*args,"full",bank,visual,detector,model,network,learned,seed)
                            row["arm"] = arm
                        else:
                            row = fusion(*args,bank,visual,detector,model,seed)
                    finally:
                        env.close()
                    if row["state"]!=entry["sha"]:
                        raise ValueError("Mismatched reset")
                    row.update(lock=digest(LOCK),device=str(lab.device),mujoco=mujoco.__version__)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
                    tmp.replace(path)
                    print("completed",path.name,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
