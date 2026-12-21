"""Simulation-only matched gripper disturbance, independent of the main benchmark."""
import json
import random
from pathlib import Path

from benchmarks import paired_v35 as trial
from jepa_lab.carry_v35 import CarryServo
from jepa_lab.protocol_v33 import digest

OUT = trial.OUT/"carry"
ARMS = {**trial.POLICIES,"guard":CarryServo}


def disturbance(cls, events):
    """Wrap the outgoing command, never supply an intervention flag to the policy."""
    class Injected(cls):
        def act(self,p,rgb=None,dual=None):
            if self.slot==1 and self.phase=="carry" and self.age==3 and "trigger" not in events:
                events["trigger"] = self.step
            action = super().act(p,rgb,dual)
            if "trigger" in events and self.step-events["trigger"]<=10:
                action = action.copy()
                action[6] = -1.
                events["forced"] = events.get("forced",0)+1
            events["detected"] = getattr(self,"loss_events",0)
            return action
    return Injected


@trial.torch.no_grad()
def main():
    import mujoco
    lock = trial.OUT/"manifest.json"
    if lock.read_text()!=json.dumps(trial.manifest(),indent=2)+"\n":
        raise ValueError("Changed sources")
    OUT.mkdir(exist_ok=True)
    trial.cv2.setNumThreads(1)
    lab = trial.Lab()
    visual = trial.VisualGate(lab,trial.load(2,lab))
    bank = trial.unpack(trial.torch.load(trial.ORIGINAL,map_location="cpu",weights_only=True))
    for start in (39,42):
        for tid in (0,1):
            path = OUT/f"carry_{tid}_{start}.json"
            if path.exists():
                continue
            rows={}
            for name,cls in ARMS.items():
                random.seed(35000+start)
                trial.np.random.seed(35000+start)
                trial.torch.manual_seed(35000+start)
                env,states,language = trial.scene("libero_10",tid)
                try:
                    events = {}
                    row = trial.run(env,states[start],language,"libero_10",start,"standard",
                                    bank,visual,disturbance(cls,events))
                    row["events"] = events
                    rows[name] = row
                finally:
                    env.close()
            if any(r["events"].get("forced")!=10 for r in rows.values()):
                print("Incomplete intervention",path,flush=True)
            for key in ("state","settled","rgb","seed"):
                if len({r[key] for r in rows.values()})!=1:
                    raise ValueError(f"Mismatched {key}")
            doc = dict(task=f"libero_10:{tid}",instruction=language,lock=digest(lock),
                       driver=digest(Path(__file__)),guard=digest(trial.ROOT/"jepa_lab/carry_v35.py"),
                       device=str(lab.device),mujoco=mujoco.__version__,results=rows)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc,allow_nan=False)+"\n")
            tmp.replace(path)
            print(path.name,flush=True)


if __name__=="__main__":
    main()
