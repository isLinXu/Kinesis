"""Calibrated pose and FK error on independent simulated RGB-D views."""
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.franka_kinematics import FrankaPandaKinematics
from rua.visual_scene import VLAPanda
from rua.vla_geometry import perceive, reachable


def measure():
    rows = []
    for seed in range(164000,164016):
        env = VLAPanda(seed)
        proposals = perceive(env.rgbd())["objects"]
        if len(proposals)!=2:
            raise ValueError("missing observation")
        for i,entry in enumerate(proposals):
            pose = entry["pose"]
            reachable(pose)
            rotation = np.asarray(pose["rotation"])
            kin = FrankaPandaKinematics()
            _,fk = kin.solve_ik(pose["tcp"],rotation=rotation,iters=80)
            # Simulator geometry is used only after the camera-only estimate.
            obj = env.objects[f"body_{i}"]
            signed = rotation[:,1]@[math.cos(obj.yaw),math.sin(obj.yaw),0]
            rows.append(dict(seed=seed,index=i,points=pose["points"],
                             center_mm=round(1000*math.dist(obj.pos[:2],entry["xy"]),3),
                             jaw_degrees=round(math.degrees(math.acos(min(1.,abs(signed)))),3),
                             fk_mm=round(1000*math.dist(fk["tcp_pos"],pose["tcp"]),3)))
    return dict(count=len(rows),maximum={key:max(row[key] for row in rows)
                                        for key in ("center_mm","jaw_degrees","fk_mm")},rows=rows)


if __name__=="__main__":
    print(json.dumps(measure(),indent=2))
