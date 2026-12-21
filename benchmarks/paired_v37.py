"""Supplement the frozen v3.7 records with the two missing v3.6 baselines."""
import json
import random
import sys
from pathlib import Path
from unittest.mock import patch

from benchmarks import run_v37 as trial
from jepa_lab.fusion_v36 import FusionServo
from jepa_lab.protocol_v33 import digest

OUT = trial.OUT.with_name("v37_paired")
LOCK = OUT/"manifest.json"
ROOT = trial.ROOT


def protocol():
    original = trial.OUT/"manifest.json"
    if trial.manifest()!=json.loads(original.read_text()):
        raise ValueError("Original v3.7 inputs changed")
    fusion = ROOT/"jepa_lab/fusion_v36.py"
    if digest(fusion)!=json.loads((OUT.parent/"v36_paired/candidate.json").read_text())["code"]:
        raise ValueError("Fusion candidate changed")
    return dict(parent=digest(original), driver=digest(Path(__file__)), fusion=digest(fusion),
                starts=list(trial.BLIND), extra={"fusion":[40,45],"v36":[45]},
                sources={s:digest(trial.OUT/f"{s}.json") for s in trial.SUITES})


@trial.torch.no_grad()
def main(arg):
    import mujoco
    spec = protocol()
    OUT.mkdir(exist_ok=True)
    if arg=="seal":
        with LOCK.open("x") as f:
            f.write(json.dumps(spec,indent=2)+"\n")
        return
    shard = int(arg)
    if shard not in range(4) or spec!=json.loads(LOCK.read_text()):
        raise ValueError("Invalid shard or changed inputs")
    trial.spatial_v34.register = trial.v34.register = trial.safe_register
    lab = trial.base.Lab()
    trial.cv2.setNumThreads(1)
    visual = trial.base.VisualGate(lab,trial.base.load(2,lab))
    detector = trial.base.Grounder()
    bank = trial.base.unpack(trial.torch.load(trial.BANK,weights_only=True))
    model = trial.Predictor(trial.MODEL)
    for k,suite in enumerate(("libero_10","libero_goal","libero_object","libero_spatial")):
        original = json.loads((trial.OUT/f"{suite}.json").read_text())
        if (original["device"],original["mujoco"])!=(str(lab.device),mujoco.__version__):
            raise ValueError("Platform mismatch")
        refs = {(r["task"],r["init"]):r for r in original["episodes"] if r["arm"]=="full"}
        for tid in range(10):
            if (10*k+tid)%4!=shard:
                continue
            for arm,starts in spec["extra"].items():
                for start in starts:
                    path = OUT/f"{suite}_{tid}_{start}_{arm}.json"
                    if path.exists():
                        continue
                    ref = refs[f"{suite}:{tid}",start]
                    random.seed(37000+start)
                    trial.np.random.seed(37000+start)
                    trial.torch.manual_seed(37000+start)
                    env,states,language = trial.scene(suite,tid)
                    try:
                        # Use the exact frozen v3.6 evaluation path. Only the constructor differs.
                        cls = FusionServo if arm=="fusion" else trial.LearnedServo
                        with patch.object(trial,"LearnedServo",cls):
                            row = trial.run(env,states[start],language,suite,tid,start,"v36",
                                            bank,visual,detector,model,None)
                    finally:
                        env.close()
                    if any(row[x]!=ref[x] for x in ("task","init","instruction","known","seed","rgb","settled","state")):
                        raise ValueError(f"Unmatched start {path.name}")
                    row.update(arm=arm,lock=digest(LOCK),device=str(lab.device),mujoco=mujoco.__version__)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
                    tmp.replace(path)
                    print("completed",path.name,flush=True)


if __name__=="__main__":
    main(sys.argv[1])
