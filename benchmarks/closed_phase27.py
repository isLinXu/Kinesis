"""Matched rollout using the same Python network, action limits and observation API."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import mujoco as mj
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.neural_push import imitate,policy,waypoints
from benchmarks.demo_cache26 import digest


class Mujoco:
    def reset(self,params):
        self.sims = []
        for h,yaw,f in params:
            model = mj.MjModel.from_xml_string(f"""
            <mujoco><option timestep="{1/120}" gravity="0 0 -9.81"/>
            <worldbody>
                <geom type="box" size=".8 .8 .02" pos="0 0 -.02" friction="{f}"/>
                <body pos="0 0 {h+.001}" quat="{np.cos(yaw/2)} 0 0 {np.sin(yaw/2)}">
                    <freejoint/><geom type="box" size="{h} {h} {h}" mass=".1" friction="{f}"/>
                </body>
                <body mocap="true" pos="-.08 0 {h}"><geom type="sphere" size=".016" friction=".25"/></body>
            </worldbody></mujoco>""")
            self.sims.append((model,mj.MjData(model)))

    def step(self,path,kick):
        obs = []
        for i,(m,d) in enumerate(self.sims):
            if kick is not None:
                d.qvel[1] += kick[i]
            for xy in path[:,i]:
                d.mocap_pos[0,:2] = xy
                mj.mj_step(m,d)
            obs.append([*d.qpos[:3],np.linalg.norm(d.qvel[:3])])
        return np.array(obs)


class Rapier:
    def __init__(self):
        self.proc = subprocess.Popen(["node",Path(__file__).parent/"rapier26/bridge27.cjs"],
                                     text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def request(self,**args):
        print(json.dumps(args,allow_nan=False),file=self.proc.stdin,flush=True)
        return np.asarray(json.loads(self.proc.stdout.readline()))

    def reset(self,params):
        self.request(reset=params.tolist())

    def step(self,path,kick):
        return self.request(path=path.tolist(),kick=None if kick is None else kick.tolist())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=10):
            raise RuntimeError("Rapier failure")


def teacher(box,goal,half):
    error = goal-box
    distance = np.linalg.norm(error,axis=1,keepdims=True)
    direction = error/distance
    return np.stack((box-.082*direction,box+(distance.clip(max=.065)-half[:,None]-.016)*direction),1)


def rollout(engine,net,seeds,mode,disturbed):
    params = np.array([np.random.default_rng(s).uniform([.02,0,.25,.55],[.03,np.pi,.7,.75]) for s in seeds])
    half = params[:,0]
    engine.reset(params[:,:3])
    goal = np.tile([.24,0.],(len(seeds),1))
    tip = np.tile([-.08,0.],(len(seeds),1))
    travel = np.zeros(len(seeds))
    attempts = np.zeros(len(seeds),int)

    def move(target,kick=None,pause=0):
        nonlocal tip
        distance = np.linalg.norm(target-tip,axis=1)
        travel[:] += distance
        steps = max(1,int(np.ceil(distance.max()/.002)))
        path = np.linspace(tip,target,steps+1)[1:]
        if pause:
            path = np.concatenate((path,np.repeat(target[None],pause,axis=0)))
        tip = target.copy()
        obs = engine.step(path,kick)
        if obs.shape!=(len(seeds),4) or not np.isfinite(obs).all():
            raise ValueError("invalid observation")
        return obs

    move(tip,pause=48)
    move(np.tile([.065,0.],(len(seeds),1)))
    move(np.tile([.015,0.],(len(seeds),1)))
    perturb = params[:,3]*np.where(np.asarray(seeds)%2,1,-1)*disturbed
    obs = move(tip,kick=perturb,pause=48)
    initial = obs.copy()
    if mode!="open":
        for _ in range(5):
            box = obs[:,:2]
            active = np.linalg.norm(goal-box,axis=1)>.024
            if not active.any():
                break
            attempts += active
            args = (box[active],goal[active],half[active])
            points = waypoints(net,*args) if mode=="neural" else teacher(*args)
            start,end = points.transpose(1,0,2)
            # Interpolate a clearance arc to the predicted pre-contact pose.
            center = box[active]
            old,new = tip[active]-center,start-center
            angle = np.arctan2(old[:,1],old[:,0])
            turn = (np.arctan2(new[:,1],new[:,0])-angle+np.pi)%(2*np.pi)-np.pi
            for t in np.linspace(0,1,13):
                a = angle+turn*t
                target = tip.copy()
                target[active] = center+np.linalg.norm(new,axis=1)[:,None]*np.c_[np.cos(a),np.sin(a)]
                move(target)
            target = tip.copy()
            target[active] = end
            obs = move(target,pause=48)
    else:
        move(goal-np.c_[half+.016,np.zeros(len(seeds))])
    final = move(tip,pause=96)
    error = np.linalg.norm(final[:,:3]-np.c_[goal,half],axis=1)*1000
    return [dict(seed=s,mode=mode,disturbed=disturbed,initial=initial[i].tolist(),
                 end=final[i].tolist(),mm=e,attempts=int(attempts[i]),travel=travel[i],
                 success=bool(e<=30 and final[i,3]<.01)) for i,(s,e) in enumerate(zip(seeds,error))]


def evaluate(out):
    torch.set_num_threads(1)
    path = out/"push.pt"
    torch.save(imitate().state_dict(),path)
    net = policy()
    net.load_state_dict(torch.load(path,weights_only=True))
    net.eval()
    for name,engine in (("mujoco",Mujoco()),("rapier",Rapier())):
        rows = []
        try:
            for disturbed in (False,True):
                for mode in ("open","teacher","neural"):
                    r = rollout(engine,net,list(range(271000,271048)),mode,disturbed)
                    print(name,disturbed,mode,sum(x["success"] for x in r),flush=True)
                    rows.extend(r)
        finally:
            if isinstance(engine,Rapier):
                engine.close()
        (out/(name+".json")).write_text(json.dumps(dict(weights=digest(path),rows=rows),allow_nan=False,indent=2))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
