"""Round-one transfer diagnostics before supervised reuse of the round-two rollouts."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_lab.protocol_v37 import DATA,OUT,TASKS,checkpoint
from jepa_lab.v37 import load


@torch.no_grad()
def main():
    net = load(1)
    result = {}
    for k in (1,2):
        blob = torch.load(checkpoint(k),weights_only=True)
        episodes = [ep for s,ids in TASKS.items() for i in ids
                    for ep in json.loads((DATA/f"r{k}_{s}_{i}.json").read_text())["rows"]]
        result[str(k)] = dict(cumulative=blob["stats"],
                              successful=sum(all(ep["final"]) for ep in episodes))
    rows = [r for ep in episodes for r in ep["rows"]]
    p,q,y,c = net(torch.tensor([r["x"] for r in rows],dtype=torch.float32))
    use = [i for i,r in enumerate(rows) if r["phase"] in ("lift","carry","place","release","retract")]
    labels = np.array([rows[i]["pose"] for i in use])
    pos = .65*np.clip(p[use,:3].numpy()*.08,-.12,.12)
    rot = .55*np.clip(p[use,3:].numpy()*.5,-.55,.55)
    target = Rotation.from_rotvec(labels[:,3:])
    def norm(x):
        return float(np.linalg.norm(x,axis=1).mean()*1000)
    idx = [i for i,r in enumerate(rows) if r["phase"]=="release"]
    stable = np.array([rows[i]["stable"] for i in idx])
    result["round1_on_round2"] = dict(windows=len(use),raw_mm=norm(labels[:,:3]),
        filtered_mm=norm(labels[:,:3]-pos),raw_deg=float(np.degrees(target.magnitude()).mean()),
        filtered_deg=float(np.degrees((target*Rotation.from_rotvec(rot).inv()).magnitude()).mean()),
        release_frames=len(idx),release_mse=float(np.mean((y[idx,0].sigmoid().numpy()-stable)**2)))
    OUT.mkdir(exist_ok=True)
    (OUT/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
