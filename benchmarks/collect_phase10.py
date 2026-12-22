"""Generate independent MuJoCo impulse, impact, release and rest episodes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.object_replay import ReplayStore
from rua.visual_scene import ClutterPanda


def collect(args):
    root,seed,episodes = args
    sim = ClutterPanda(seed)
    m,d = sim.model,sim.data
    rng = np.random.default_rng(seed)
    joints = [d.joint(k) for k in sim.objects]
    dims = [[o.radius,o.height/2] for o in sim.objects.values()]
    data = np.empty((episodes,10,4,11),np.float32)
    for episode in data:
        mj.mj_resetData(m,d)
        d.ctrl[:7] = d.qpos[:7] = sim.kin.q
        d.ctrl[7] = 255
        d.qpos[7:9] = .04
        d.mocap_pos[0] = [0,0,-2]
        # Two separated pairs. Launch one partner toward the other with random gap.
        for i,j in enumerate(joints):
            sign = 1 if i<2 else -1
            j.qpos[0] = sign*(-.17-(i%2)*rng.uniform(.066,.125))
            j.qpos[1] = .13+rng.uniform(-.016,.016)
            if i%2:
                j.qvel[0] = sign*rng.uniform(.2,1.55)
                j.qvel[1] = rng.uniform(-.15,.15)
            elif rng.random()<.55:
                j.qpos[2] += rng.uniform(.01,.16)
                j.qvel[:3] = rng.uniform(-.25,.25,3)
        for row in episode:
            row[:,:3] = [j.qpos[:3] for j in joints]
            row[:,3:6] = [j.qvel[:3] for j in joints]
            row[:,6:8] = dims
            mj.mj_step(m,d,nstep=20)
            row[:,8:] = [j.qpos[:3] for j in joints]
    ReplayStore(root).append(seed,data.reshape(-1,4,11))
    return episodes*40


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root")
    p.add_argument("--start",type=int,default=310000)
    p.add_argument("--shards",type=int,default=50)
    p.add_argument("--episodes",type=int,default=60)
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--test-only",action="store_true",help="Independent confirmation on seeds ending in 9")
    a=p.parse_args()
    if a.test_only and a.start%10!=9:
        p.error("Test-only seeds must end in 9")
    step = 10 if a.test_only else 1
    with ProcessPoolExecutor(a.workers) as pool:
        print(sum(pool.map(collect,[(a.root,i,a.episodes) for i in range(a.start,a.start+a.shards*step,step)])))
