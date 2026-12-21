"""Fit paired visual templates without using any blind scene or holdout prompt."""
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v34 import scene, image, settle, label, state_hash, _parse_bddl_subgoals
from benchmarks.official.suite_libero import (_stove_knob_info, _microwave_info,
                                                _drawer_info_from_region)
from jepa_lab.protocol_v35 import SUITES, HOLDOUT, TRAIN, FOLDER, VIEWS


def camera(sim,name):
    i = sim.model.camera_name2id(name)
    return dict(f=float(128/np.tan(np.deg2rad(sim.model.cam_fovy[i])*.5)),
                rot=sim.data.cam_xmat[i].reshape(3,3)@np.diag([1.,-1.,-1.]),
                origin=sim.data.cam_xpos[i].copy())


def geometry(env,goal):
    op,src,dst = goal
    if op=="turnon":
        knob = _stove_knob_info(env.sim,src)
        pos = knob["tip"]
        data = dict(center=pos,grasp=pos,dest=knob["anchor"],rot=np.eye(3),drawer=False)
        noun = "stove knob"
    elif op=="close" and "microwave" in src:
        info = _microwave_info(env.sim,src)
        pos = info["handle"]
        data = dict(center=pos,grasp=pos,dest=info["anchor"],rot=np.eye(3),drawer=False)
        noun = "microwave door"
    elif op in ("open","close"):
        data = label(env,("open",src,None))
        noun = "drawer handle"
    else:
        data = label(env,goal)
        noun = src.rsplit("_",1)[0].replace("_"," ").replace("akita ","")
        if "mug" in src:
            data["grasp"] = data["center"]+np.array([0.,.036,.048])
        if "plate" in src and "stove" in dst:
            op = "push"
    if data["dest"] is None:
        raise ValueError(f"Missing supervised destination for {goal}")
    data.update(noun=noun,op=op)
    return data


def main():
    FOLDER.mkdir(exist_ok=True,parents=True)
    for suite in SUITES:
        for tid in range(10):
            if tid in HOLDOUT[suite]:
                continue
            path = FOLDER/f"{suite}_{tid}.pt"
            if path.exists():
                continue
            env,states,language = scene(suite,tid)
            try:
                env.seed(3500)
                env.reset()
                samples = []
                for init in TRAIN:
                    env.set_init_state(states[init])
                    settle(env)
                    goals = _parse_bddl_subgoals(env)
                    labels = [geometry(env,g) for g in goals]
                    frames = [torch.from_numpy(image(env,name)) for name in VIEWS]
                    samples.append(dict(init=init,state=state_hash(states[init]),frames=frames,labels=labels))
                cams = [camera(env.sim,name) for name in VIEWS]
                tmp = path.with_suffix(".tmp.pt")
                torch.save(dict(language=language,cameras=cams,samples=samples),tmp)
                tmp.replace(path)
                print(suite,tid,[t["noun"] for t in labels],flush=True)
            finally:
                env.close()


if __name__=="__main__":
    main()
