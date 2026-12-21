"""Symmetric fallback when the destination crop is smaller than its template."""
from pathlib import Path
import json
import random
from benchmarks import paired_v35 as trial
from jepa_lab.spatial_v34 import predict


class EdgeStart:
    def start(self, rgb):
        self.initial = []
        self.fallback = []
        for i,slot in enumerate(self.scene["slots"]):
            anchor = slot["destination"]
            uv = anchor["uv"]
            lo = trial.np.maximum(trial.np.floor(uv.min(0))-20,0)
            hi = trial.np.minimum(trial.np.ceil(uv.max(0))+21,rgb.shape[:2][::-1])
            invalid = any(hi-lo < anchor["patches"][0].shape[:2][::-1])
            if invalid:
                self.fallback.append(i)
            self.initial.append(predict(rgb,slot,self.scene["camera"],
                                        "coarse" if invalid else self.mode))
        if not self.fallback:
            raise ValueError("No clipped slot, use the main runner")
        self.pose = self.initial[0].copy()


@trial.torch.no_grad()
def main():
    import mujoco
    lock = trial.OUT/"manifest.json"
    if lock.read_text()!=json.dumps(trial.manifest(),indent=2)+"\n":
        raise ValueError("Changed protocol")
    trial.cv2.setNumThreads(1)
    lab = trial.Lab()
    visual = trial.VisualGate(lab,trial.load(2,lab))
    bank = trial.unpack(trial.torch.load(trial.BANK,map_location="cpu",weights_only=True))
    for init in trial.STARTS["standard"]:
        path = trial.OUT/f"libero_10_9_{init}_standard.json"
        if path.exists():
            continue
        rows = {}
        for name,cls in trial.POLICIES.items():
            random.seed(35000+init)
            trial.np.random.seed(35000+init)
            trial.torch.manual_seed(35000+init)
            env,states,language = trial.scene("libero_10",9)
            try:
                chosen,kind = trial.shared_scene({},bank,language)
                rows[name] = trial.run(env,states[init],language,"libero_10",init,"standard",
                                       {language:chosen},visual,type("Clipped",(EdgeStart,cls),{}))
            finally:
                env.close()
        for key in ("seed","init","state","settled","rgb"):
            if rows["v34"][key]!=rows["v35"][key]:
                raise ValueError(f"Unmatched {key}")
        doc = dict(task="libero_10:9",condition="standard",instruction=language,bank=kind,
                   lock=trial.digest(lock),edge_driver=trial.digest(Path(__file__)),
                   mujoco=mujoco.__version__,device=str(lab.device),results=rows)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False)+"\n")
        tmp.replace(path)
        print(path.name,flush=True)


if __name__=="__main__":
    main()
