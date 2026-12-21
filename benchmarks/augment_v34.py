"""Render isolated pose variations in non-test scenes. Never change test physics."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v34 import scene, label, image, _parse_bddl_subgoals, _drawer_info_from_region
from jepa_lab.dataset import LIBERO_BENCH_TASKS
from jepa_lab.protocol_v34 import TRAIN,DEV,DATA


def main():
    rng = np.random.default_rng(340)
    data = {}
    for suite,tid in LIBERO_BENCH_TASKS:
        env,states,language = scene(suite,tid)
        try:
            env.seed(3401)
            env.reset()
            env.set_init_state(states[0])
            groups = []
            for goal in _parse_bddl_subgoals(env):
                op,src,_ = goal
                samples = []
                for i in range(128):
                    split = TRAIN if i<112 else DEV
                    init = split[i%len(split)]
                    env.set_init_state(states[init])
                    sim = env.sim
                    if op=="open":
                        joint = _drawer_info_from_region(sim,src)["joint_name"]
                        sim.data.set_joint_qpos(joint,-rng.uniform(0,.13))
                    else:
                        joint = env.env.objects_dict[src].joints[0]
                        q = np.asarray(sim.data.get_joint_qpos(joint)).copy()
                        q[:3] += rng.uniform([-.018,-.018,.005],[.018,.018,.075])
                        delta = Rotation.from_rotvec(rng.uniform([-.22,-.22,-.50],[.22,.22,.50]))
                        q[3:] = np.roll((delta*Rotation.from_quat(np.roll(q[3:],-1))).as_quat(),1)
                        sim.data.set_joint_qpos(joint,q)
                    sim.forward()
                    samples.append(dict(init=init,rgb=torch.from_numpy(image(env)),label=label(env,goal)))
                groups.append(samples)
            data[language] = groups
            print(suite,tid,len(groups),flush=True)
        finally:
            env.close()
    torch.save(data,DATA.with_name("v34_aug.pt"))


if __name__=="__main__":
    main()
