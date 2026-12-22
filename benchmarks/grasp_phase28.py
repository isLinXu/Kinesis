"""One frozen neural grasp policy across two independent contact solvers."""
import json
import subprocess
from pathlib import Path
import sys
import numpy as np
import torch
import mujoco as mj
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.grasp_servo import train,policy,decode,camera,fingers,HOME,landmarks,PALETTE
from benchmarks.demo_cache26 import digest
from benchmarks.closed_phase27 import Rapier


def scene(seed):
    rng = np.random.default_rng(seed)
    x,y = rng.uniform(-.045,.045,2)
    r = Rotation.from_euler("xyz",rng.uniform([-.12,-.12,-.85],[.12,.12,.85]))
    q = r.as_quat().tolist()
    parts = [[[.028,.027,.005],[0,0,-.031],[0,0,0,1],.04],
             [[.012,.016,.025],r.apply([0,0,-.009]).tolist(),q,.025],
             [[.032,.021,.006],r.apply([0,0,.022]).tolist(),q,.035]]
    if seed%2:
        parts[0][0] = [.022,.034,.005]
        parts[1][0][0] = .014
    return dict(pos=[x,y,.037],parts=parts)


class Bridge(Rapier):
    def __init__(self):
        self.proc = subprocess.Popen(["node",Path(__file__).parent/"rapier26/grasp28.cjs"],
                                     text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def reset(self,scenes):
        self.request(scene=scenes)


def vec(a):
    return " ".join(map(str,a))


class Physics:
    def reset(self,scenes):
        self.sims = []
        for s in scenes:
            pieces = "".join(f'<geom type="box" size="{vec(size)}" pos="{vec(offset)}" quat="{vec(np.roll(q,1))}" mass="{mass}" friction=".6"/>'
                             for size,offset,q,mass in s["parts"])
            tips = "".join(f'<body pos="{sign*.051} 0 .16"><freejoint/><geom mass="100" type="box" size=".005 .013 .006" friction=".7"/></body>'
                           for sign in (-1,1))
            m = mj.MjModel.from_xml_string(f"""<mujoco><option timestep="{1/240}"/>
                <worldbody><geom type="box" size=".5 .5 .02" pos="0 0 -.02" friction=".6"/>
                <body pos="{vec(s['pos'])}"><freejoint/>{pieces}</body>{tips}</worldbody></mujoco>""")
            self.sims.append((m,mj.MjData(m)))

    def step(self,path,kick):
        obs = []
        for i,(m,d) in enumerate(self.sims):
            if kick is not None:
                d.qvel[1] += kick[i]
            # Mocap bodies have no contact velocity. Prescribe both pose and
            # tangent velocity to two high-inertia free fingers at each step.
            q = d.qpos[7:].reshape(2,7)
            v = d.qvel[6:].reshape(2,6)
            for p in path[:,i]:
                target = p[:6].reshape(2,3)
                quat = p[[9,6,7,8]]
                v[:,:3] = (target-q[:,:3])/m.opt.timestep
                for k in range(2):
                    mj.mju_subQuat(v[k,3:],quat,q[k,3:])
                v[:,3:] /= m.opt.timestep
                mj.mj_step(m,d)
                q[:,:3] = target
                q[:,3:] = quat
            obs.append([*d.qpos[:3],*d.qpos[4:7],d.qpos[3],np.linalg.norm(d.qvel[:3])])
        return np.array(obs)


def raster(points):
    # Synthetic camera raster, no simulator pose supplied to the detector.
    rgb = np.zeros((480,640,3),"u1")
    z = np.zeros((480,640),"f")
    for (x,y,depth),color in zip(points,PALETTE):
        u,v = np.rint([x,y]).astype(int)
        area = np.s_[v-2:v+3,u-2:u+3]
        rgb[area] = color
        z[area] = np.round(depth,3)
    return landmarks(rgb,z)


def rollout(engine,net,seeds,mode):
    scenes = [scene(s) for s in seeds]
    engine.reset(scenes)
    local = Rotation.from_quat([s["parts"][1][2] for s in scenes])
    n = len(seeds)
    state = np.tile(HOME,(n,1))
    rng = np.random.default_rng(2801)
    attempts = np.zeros(n,int)
    history = []
    trace = []

    def move(cmd,steps,kick=None):
        nonlocal state
        path = np.linspace(state,cmd,steps+1)[1:]
        state = cmd.copy()
        result = engine.step(fingers(path.reshape(-1,7)).reshape(steps,n,10),kick)
        if result.shape!=(n,8) or not np.isfinite(result).all():
            raise ValueError("invalid physics")
        return result

    def observe(obs):
        rot = Rotation.from_quat(obs[:,3:7])*local
        return camera(obs[:,:3],rot.as_matrix(),rng.normal(size=(n,4,3))*[.1,.1,.00018])

    obs = move(state,60)
    initial = observe(obs)
    kick = np.where(np.asarray(seeds)%2,.58,-.58) if mode in ("stale","feedback","raster") else None
    obs = move(state,120,kick)
    shifted = obs.copy()
    for trial in range(2 if mode=="miss" else 1):
        # Retry only if the top markers are still at table height.
        active = np.ones(n,bool) if not trial else np.median(camera(obs[:,:3],(Rotation.from_quat(obs[:,3:7])*local).as_matrix(),0)[:,:,2],axis=1)>.50
        if not active.any():
            break
        attempts += active
        for phase,cycles,steps in ((0,1,100),(1,3,48),(2,2,42),(3,4,42)):
            for _ in range(cycles):
                pixels = initial if mode=="stale" else observe(obs)
                if mode=="raster":
                    pixels = np.stack([raster(p) for p in pixels])
                command = state.copy()
                cmd = decode(net,pixels[active],np.full(active.sum(),phase))
                # Hold the last stable horizontal grasp during the loaded lift.
                if phase==3:
                    cmd[:,:2] = state[active,:2]
                    cmd[:,3:6] = state[active,3:6]
                if mode=="miss" and trial==0:
                    cmd[:,6] = HOME[6]
                command[active] = cmd
                # Interpolate each prediction with a bounded maximum translation.
                delta = command[:,:3]-state[:,:3]
                command[:,:3] = state[:,:3]+delta*np.minimum(1.,steps*.0012/np.linalg.norm(delta,axis=1,keepdims=True).clip(1e-8))
                obs = move(command,steps)
                trace.append(dict(trial=trial,phase=phase,markers=pixels[0].tolist(),
                                  applied=command[0].tolist(),result=obs[0].tolist()))
        obs = move(state,90)
        history.append(obs[:,2].copy())
    heights = [obs[:,2].copy()]
    for _ in range(4):
        obs = move(state,30)
        heights.append(obs[:,2].copy())
    return [dict(seed=s,mode=mode,trace=trace if i==0 else [],shift=shifted[i,:3].tolist(),attempts=int(attempts[i]),
                 lifts=[float(h[i]) for h in history],minimum=float(np.min(heights,axis=0)[i]),
                 end=obs[i].tolist(),success=bool(min(h[i] for h in heights)>.105 and obs[i,7]<.03))
            for i,s in enumerate(seeds)]


def evaluate(out):
    torch.set_num_threads(1)
    path = out/"servo.pt"
    if not path.exists():
        torch.save(train().state_dict(),path)
    net = policy()
    net.load_state_dict(torch.load(path,weights_only=True))
    net.eval()
    for name,engine in (("mujoco",Physics()),("rapier",Bridge())):
        results = []
        try:
            for split,seeds in (("development",range(281000,281024)),("held_out",range(282000,282032))):
                for mode in ("clean","stale","feedback","miss","raster"):
                    rows = rollout(engine,net,seeds,mode)
                    for row in rows:
                        row["split"] = split
                    results.extend(rows)
                    print(name,split,mode,sum(r["success"] for r in rows),flush=True)
        finally:
            if name=="rapier":
                engine.close()
        (out/(name+".json")).write_text(json.dumps(dict(weights=digest(path),rows=results),indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
