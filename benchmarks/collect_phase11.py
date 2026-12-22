"""Paired Panda contact interventions. Targets come from initial RGB-D only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_scene import DensePanda
from rua.visual_pick import proposals, read_robot
from rua.embodiment import ActionCommand


def trial(seed):
    env = DensePanda(seed)
    target = seed%6
    oid = f"body_{target}"
    rows = proposals(env.rgbd(),True)
    if len(rows)!=6:
        raise ValueError("Incomplete view")
    obj = rows[target]
    x,y = obj["xy"]
    z = max(.049,obj["height"]*.63)
    results = []
    for speed in (.014,.007):
        env.reset()
        trace = []
        def move(goal,limit,grip=0.,ticks=0,stage="approach"):
            for i in range(ticks or 75):
                diff = np.array(goal)-env.ee_pos
                d = np.linalg.norm(diff)
                if not ticks and d<.005:
                    return
                cmd = diff*min(.78,limit/max(d,1e-9))
                before = read_robot(env)
                pads = env.pad_loads
                start = np.array(env.objects[oid].pos)
                env.step(ActionCommand(*cmd,gripper_cmd=grip),.04)
                if stage!="approach":
                    trace.append(dict(stage=stage,cmd=cmd.tolist(),pads=pads,vel=before["ee_vel"],
                        grip=before["gripper"],held=before["held_object"],
                        delta=(np.array(env.objects[oid].pos)-start).tolist(),
                        tcp=(np.array(env.ee_pos)-before["ee_pos"]).tolist(),
                        after=env.held_object_id==oid,force=env.grip_force))
                if stage=="lift" and env.held_object_id!=oid:
                    return
        move([x,y,.23],.017)
        move([x,y,z],.017)
        move([x,y,z],.017,-1.,9,"close")
        if env.held_object_id==oid:
            move([x,y,.225],speed,stage="lift")
        success = bool(env.held_object_id==oid and env.objects[oid].pos[2]>.16)
        results.append(dict(seed=seed,target=target,width=obj["width"],height=obj["height"],
                            speed=speed,success=success,trace=trace))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--start",type=int,default=510000)
    p.add_argument("--count",type=int,default=144)
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("x") as f:
        for pair in pool.map(trial,range(a.start,a.start+a.count)):
            print(pair[0]["seed"],[(r["success"],len(r["trace"])) for r in pair],flush=True)
            f.write(json.dumps(pair,allow_nan=False)+"\n")
