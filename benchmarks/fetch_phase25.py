"""Paired external-environment evaluation of the existing Kinesis Fetch MPC adapter."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import argparse
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.official.suite_gymnasium_robotics import step_fetch_policy,UniversalJEPAMPC

SEEDS = range(253000,253256)
MODES = ("clean","monitor","miss","recover")


def depth_cloud(world,offset):
    import mujoco
    v,u = np.indices((128,128))
    if offset is None:
        at = np.array([1.3,.75,1.2])
        rays = np.stack(((u-63.5)/190,(63.5-v)/190,-np.ones_like(v)),axis=-1).reshape(-1,3)
    else:
        at = np.array([1.63,.75+offset,.71])
        rays = np.stack((1.34+(u-63.5)*.004,.75+(63.5-v)*.004,np.full_like(v,.45,dtype=float)),
                        axis=-1).reshape(-1,3)-at
    rays /= np.linalg.norm(rays,axis=1,keepdims=True)

    ids = np.empty(len(v)*len(u),np.int32)
    dist = np.empty(len(ids))
    mujoco.mj_multiRay(world.model,world.data,at,rays.ravel(),None,1,-1,ids,dist,len(ids),1.5)
    return at+rays[dist>0]*dist[dist>0,None]


def scan(world,overhead):
    if overhead:
        return localize(depth_cloud(world,None),median=True)
    return localize(np.concatenate([depth_cloud(world,a) for a in (-.32,.32)]))


def localize(points,median=False):
    # The calibrated table height and cube size are known. No object ID is used.
    top = points[np.abs(points[:,2]-.45)<.002]
    if len(top)<45:
        return None
    center = np.median(top,axis=0)
    patch = top[np.linalg.norm(top[:,:2]-center[:2],axis=1)<.039]
    if len(patch)<45 or np.any(np.ptp(patch[:,:2],axis=0)<.028):
        return None
    if median:
        return np.median(patch,axis=0)-[0,0,.025]
    return (patch.max(0)+patch.min(0))/2-[0,0,.025]


def observe(obs,position):
    # No simulator object pose, velocity, success flag or achieved goal enters MPC.
    state = np.zeros_like(obs["observation"])
    state[:3] = obs["observation"][:3]
    state[9:11] = obs["observation"][9:11]
    state[3:6] = position
    return dict(observation=state,desired_goal=obs["desired_goal"].copy())


def run(env,seed,mode,overhead,transform=None):
    obs,_ = env.reset(seed=seed)
    mpc = UniversalJEPAMPC(cem_samples=36,seed=seed)
    phase,t = "approach",0
    start = scan(env.unwrapped,overhead)
    if start is None:
        return dict(seed=seed,mode=mode,reason="no_surface",success=False,steps=0)
    # Scoring reference recorded only after the visual estimate.
    error = float(1000*np.linalg.norm(start-obs["achieved_goal"]))
    injected,retried = False,False
    retreat,stable = 0,0
    for step in range(50):
        ee = obs["observation"][:3]
        withdrawing = retreat>0
        if withdrawing:
            action = np.array([0.,0.,.85,1.])
            retreat -= 1
        else:
            pos = ee if phase=="carry" else start
            action,_,_,phase,t = step_fetch_policy("FetchPickAndPlace",observe(obs,pos),mpc,phase,t)
            if mode in ("miss","recover") and not injected and action[3]<0:
                action[3] = 1.
                if phase=="carry":
                    injected = True
        obs,_,terminated,truncated,info = env.step(action if transform is None else transform(action))
        stable = stable+1 if info["is_success"] else 0
        # Recovery sees only measured finger width after four close commands.
        opening = float(obs["observation"][9:11].sum())
        if mode in ("recover","monitor") and not retried and phase=="carry" and t==0:
            if opening>.068 or opening<.025:
                retreat = 4
                retried = True
        if withdrawing and not retreat:
            start = scan(env.unwrapped,overhead)
            if start is None:
                break
            phase,t = "approach",0
        if terminated or truncated:
            break
    success = stable>=5 and step==49
    return dict(seed=seed,mode=mode,mm=error,steps=step+1,success=success,
                reason="verified" if success else "reacquisition_failed" if start is None else "not_stable",
                fault=injected,retried=retried,stable_steps=stable)


def batch(seeds,overhead):
    import gymnasium as gym
    import gymnasium_robotics as robotics
    gym.register_envs(robotics)
    env = gym.make("FetchPickAndPlace-v4")
    try:
        return [run(env,seed,mode,overhead) for seed in seeds for mode in MODES]
    finally:
        env.close()


def evaluate(out,overhead):
    seeds = SEEDS[:128] if overhead else SEEDS
    with ProcessPoolExecutor(4) as pool:
        rows = [r for group in pool.map(partial(batch,overhead=overhead),[seeds[i:i+32] for i in range(0,len(seeds),32)]) for r in group]
    counts = {}
    for label,group in [("development",rows[:512]),("held_out",rows[512:])]:
        counts[label] = {mode:sum(r["success"] for r in group if r["mode"]==mode) for mode in MODES}
    if overhead:
        counts = counts["development"]
    out.write_text(json.dumps(dict(env="FetchPickAndPlace-v4",successes=counts,rows=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("--overhead",action="store_true")
    args = parser.parse_args()
    evaluate(args.out,args.overhead)
