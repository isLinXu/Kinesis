"""Training-only pose labels and post-decision metrics. Never imported by policy."""
from pathlib import Path
import hashlib
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MUJOCO_GL","glfw")
import numpy as np
import torch
from benchmarks.official.suite_libero import (_get_body_geom_stats,_drawer_info_from_region,
                                               _resolve_mujoco_pos,_parse_bddl_subgoals)
from jepa_lab.dataset import LIBERO_BENCH_TASKS, _ensure_libero_config
from jepa_lab.protocol_v34 import TRAIN,DEV,BLIND,DATA,SIZE,SETTLE


def settle(env):
    for _ in range(SETTLE):
        obs,_,done,_ = env.step(np.array([0.,0.,0.,0.,0.,0.,-1.]))
        if done:
            raise RuntimeError("Unexpected termination during initial settling")
    return obs


def state_hash(state):
    return hashlib.sha256(np.asarray(state,dtype="<f8").tobytes()).hexdigest()


def scene(suite,tid):
    _ensure_libero_config()
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite import macros
    if macros.IMAGE_CONVENTION!="opengl":
        raise RuntimeError("Unexpected camera convention")
    task = benchmark.get_benchmark_dict()[suite]().get_task(tid)
    states = torch.load(Path(get_libero_path("init_states"))/task.problem_folder/task.init_states_file,
                        map_location="cpu",weights_only=False)
    hashes = [state_hash(s) for s in states]
    if any(hashes.count(hashes[i])!=1 for i in BLIND):
        raise ValueError("Duplicate test state")
    bddl = Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl),use_camera_obs=False,
                             camera_heights=SIZE,camera_widths=SIZE)
    return env,states,task.language


def image(env,name="agentview",size=SIZE):
    return env.sim.render(camera_name=name,width=size,height=size,depth=False)[::-1].copy()


def calibration(sim):
    i = sim.model.camera_name2id("agentview")
    f = .5*SIZE/np.tan(np.deg2rad(sim.model.cam_fovy[i])*.5)
    rot = sim.data.cam_xmat[i].reshape(3,3) @ np.diag([1.,-1.,-1.])
    return dict(f=float(f),rot=rot,origin=sim.data.cam_xpos[i].copy())


def label(env,goal):
    op,src,dst = goal
    sim = env.sim
    if op=="open":
        info = _drawer_info_from_region(sim,src)
        center = info["handle_pos"]
        direction = info["open_dir"]
        rot = np.stack([direction,np.cross([0.,0.,1.],direction),[0.,0.,1.]],axis=1)
        return dict(center=center,rot=rot,grasp=center-.016*direction-[0,0,.004],
                    dest=center+.14*direction,drawer=True)
    lo,hi,mid,q = _get_body_geom_stats(sim,src)
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_quat(np.roll(q,-1)).as_matrix()
    center = _resolve_mujoco_pos(env.env,src)
    grasp = mid.copy()
    if "bowl" in src:
        grasp[1] += .047
        grasp[2] = hi[2]-.01 if hi[2]-lo[2]>.01 else center[2]+.024
    elif "wine_bottle" in src:
        grasp[2] = lo[2]+.075
    elif "cream_cheese" in src or "butter" in src:
        grasp[2] += .002
        if mid[2]<.50 and np.hypot(mid[0]+.51,mid[1])>.58:
            grasp[0] = max(lo[0]+.005,min(mid[0],.064))
    else:
        grasp[2] = mid[2]+.010 if hi[2]-lo[2]>.02 else center[2]+.035
    return dict(center=center,rot=rot,grasp=grasp,dest=_resolve_mujoco_pos(env.env,dst),drawer=False)


def main():
    data = {}
    for suite,tid in LIBERO_BENCH_TASKS:
        env,states,language = scene(suite,tid)
        try:
            env.seed(3400)
            env.reset()
            samples = []
            for init in TRAIN+DEV:
                env.set_init_state(states[init])
                settle(env)
                goals = _parse_bddl_subgoals(env)
                samples.append(dict(init=init,state=state_hash(states[init]),rgb=torch.from_numpy(image(env)),
                                    labels=[label(env,g) for g in goals]))
            data[language] = dict(camera=calibration(env.sim),samples=samples)
            print(suite,tid,len(samples),len(goals),flush=True)
        finally:
            env.close()
    tmp = DATA.with_suffix(".tmp.pt")
    torch.save(data,tmp)
    tmp.replace(DATA)


if __name__=="__main__":
    main()
