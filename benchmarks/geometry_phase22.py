"""Compare calibrated observations against simulator truth only after reconstruction."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.pose_world import TiltedWorld,reconstruct
from rua.multitask import COLORS
from rua.visual_pick import Blocked


def measure(seed):
    rng = np.random.default_rng(seed)
    poses = {c:[*rng.uniform(-12,12,2).tolist(),float(rng.uniform(-180,180))] for c in COLORS[:3]}
    env = TiltedWorld(seed,poses)
    try:
        rows,_,_ = reconstruct(env,"bars")
        extra = False
    except Blocked:
        try:
            rows,_,_ = reconstruct(env,"bars",True)
            extra = True
        except Blocked as exc:
            return dict(seed=seed,poses=poses,reason=str(exc),measurements=[])
    measures = []
    for i,o in enumerate(env.objects.values()):
        color = COLORS[(i+seed)%3]
        basis = Rotation.from_euler("xyz",poses[color],degrees=True).as_matrix()
        pose = rows[color]["pose"]
        rot = np.asarray(pose["rotation"])
        measures.append(dict(color=color,center_mm=float(1000*np.linalg.norm(np.subtract(o.pos,pose["center"]))),
            normal_deg=float(np.degrees(np.arccos(np.clip(-rot[:,2]@basis[:,2],-1,1)))),
            jaw_deg=float(np.degrees(np.arccos(np.clip(abs(rot[:,1]@basis[:,0]),0,1))))))
    return dict(seed=seed,poses=poses,extra=extra,measurements=measures)


if __name__=="__main__":
    rows = [measure(i) for i in range(78000,78040)]
    values = [m for r in rows for m in r["measurements"]]
    metrics = {k:dict(zip(("median","p95","max"),np.percentile([v[k] for v in values],[50,95,100]).tolist()))
               for k in ("center_mm","normal_deg","jaw_deg")}
    print(len(values),metrics)
    Path(sys.argv[1]).write_text(json.dumps(dict(metrics=metrics,objects=len(values),rows=rows),indent=2))
