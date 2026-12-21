"""Exploratory forced missed pickup. Separate from the 320 clean episodes."""
import sys
import json
from pathlib import Path
from benchmarks import paired_v36 as trial
from jepa_lab.recovery_v36 import RecoveryServo

old,base = trial.old,trial.base
np,torch = trial.np,trial.torch
OUT = trial.OUT/"miss"
from jepa_lab.fusion_v36 import FusionServo
ARMS = dict(learned=old.LearnedServo,fusion=FusionServo,repair=RecoveryServo)


def inject(ctrl,events):
    action = ctrl.control
    def wrap(p,images,dual):
        phase,j = ctrl.phase,ctrl.slot
        force = j==0 and ((phase=="close" and "lift" not in events)
                          or (phase=="lift" and ctrl.age<5 and not events.get("finished")))
        if phase=="lift" and j==0 and ctrl.age==0 and "lift" not in events:
            events["lift"] = ctrl.step
        if phase=="lift" and ctrl.age==5:
            events["finished"] = True
        out = action(p,images,dual)
        if force:
            out = out.copy()
            out[6] = -1.
            events["forced"] = events.get("forced",0)+1
        return out
    ctrl.control = wrap


@torch.no_grad()
def main():
    import mujoco
    OUT.mkdir(exist_ok=True)
    lock = OUT/"manifest.json"
    spec = dict(parent=trial.digest(trial.LOCK),candidate=trial.digest(trial.ADD),
                driver=trial.digest(Path(__file__)),code=trial.digest(old.ROOT/"jepa_lab/recovery_v36.py"),
                starts=list(trial.STARTS),tasks=[0,1,7],arms=list(ARMS),forced=16)
    if sys.argv[1]=="seal":
        trial.seal(lock,spec)
        return
    if (spec!=json.loads(lock.read_text()) or trial.plan()!=json.loads(trial.LOCK.read_text())
            or trial.digest(old.ROOT/"jepa_lab/fusion_v36.py")!=json.loads(trial.ADD.read_text())["code"]):
        raise ValueError("Protocol changed")
    old.spatial_v34.register = old.v34.register = trial.placement_v35.register = old.safe_register
    trial.cv2.setNumThreads(1)
    lab = base.Lab()
    visual = base.VisualGate(lab,base.load(2,lab))
    grounder = base.Grounder()
    bank = base.unpack(torch.load(old.BANK,weights_only=True))
    model = old.Predictor(old.MODEL)
    start = int(sys.argv[1])
    assert start in trial.STARTS
    for tid in spec["tasks"]:
        for arm,cls in ARMS.items():
            path = OUT/f"basket_{tid}_{start}_{arm}.json"
            if path.exists():
                continue
            trial.random.seed(36000+start)
            np.random.seed(36000+start)
            torch.manual_seed(36000+start)
            env,states,language = old.scene("libero_10",tid)
            try:
                ctrl = cls(bank,language,"full",visual,grounder,model)
                events = {}
                inject(ctrl,events)
                row = trial.rollout(env,states[start],language,"libero_10",start,arm,ctrl)
            finally:
                env.close()
            ref = json.loads((trial.OUT/f"libero_10_{tid}_{start}_learned.json").read_text())
            if any(row[k]!=ref[k] for k in ("instruction","rgb","state","settled","seed")):
                raise ValueError("Start mismatch")
            row.update(events=events,task=ref["task"],lock=trial.digest(lock),
                       device=str(lab.device),mujoco=mujoco.__version__)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
            tmp.replace(path)
            print("completed",path.name,flush=True)


if __name__=="__main__":
    main()
