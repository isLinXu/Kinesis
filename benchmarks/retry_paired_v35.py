"""Recover incomplete pairs with two separately constructed, identically seeded scenes.

Reuses the sealed run() and never overwrites a completed pair. Keep the extra
driver digest for these pairs. Only run after the corresponding worker exits.
"""
import random
import time

from benchmarks import paired_v35 as trial
from jepa_lab.protocol_v33 import digest


@trial.torch.no_grad()
def main():
    import sys
    from pathlib import Path
    import json
    import mujoco

    suite = sys.argv[1]
    starts = [int(sys.argv[2])] if len(sys.argv)>2 else trial.STARTS["standard"]
    assert suite in trial.SUITES and set(starts)<=set(trial.STARTS["standard"])
    lock = trial.OUT/"manifest.json"
    if lock.read_text()!=json.dumps(trial.manifest(),indent=2)+"\n":
        raise ValueError("Changed protocol")
    trial.cv2.setNumThreads(1)
    lab = trial.Lab()
    visual = trial.VisualGate(lab,trial.load(2,lab))
    native,expanded = [trial.unpack(trial.torch.load(f,map_location="cpu",weights_only=True))
                       for f in (trial.ORIGINAL,trial.BANK)]
    for init in starts:
        for tid in range(10):
            path = trial.OUT/f"{suite}_{tid}_{init}_standard.json"
            if path.exists():
                continue
            rows = {}
            begin = time.monotonic()
            for name,cls in trial.POLICIES.items():
                random.seed(35000+init)
                trial.np.random.seed(35000+init)
                trial.torch.manual_seed(35000+init)
                env,states,language = trial.scene(suite,tid)
                try:
                    chosen,kind = trial.shared_scene(native,expanded,language)
                    rows[name] = trial.run(env,states[init],language,suite,init,"standard",
                                           {language:chosen},visual,cls)
                finally:
                    env.close()
            mismatches = [k for k in ("seed","init","state","settled","rgb")
                          if rows["v34"][k]!=rows["v35"][k]]
            if mismatches:
                print("Rejected",path,mismatches,flush=True)
                continue
            doc = dict(task=f"{suite}:{tid}",condition="standard",instruction=language,bank=kind,
                       lock=digest(lock),fresh_scene_driver=digest(Path(__file__)),
                       mujoco=mujoco.__version__,device=str(lab.device),results=rows)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False)+"\n")
            tmp.replace(path)
            print(path.stem,round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    main()
