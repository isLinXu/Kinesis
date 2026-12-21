"""Sample new physical states directly from LIBERO. Teacher access is training only."""
import json
from pathlib import Path
import random
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v34 import scene, settle, state_hash, _parse_bddl_subgoals
from benchmarks.data_v35 import geometry
from benchmarks.data_v37 import contacts,predicate
from benchmarks.run_v34 import horizon
from benchmarks.official.suite_libero import LiberoPolicyController
from benchmarks.official.jepa_mpc_policy import UniversalJEPAMPC
from jepa_lab.dataset import extract_proprio9
from jepa_lab.protocol_v38 import TRAIN,STREAMS,SUITES,BLIND,DEV,STARTS,DATA,HOLDOUT,seed


def sample(env,official,stream,suite,tid,previous):
    for attempt in range(30):
        key = seed(stream,suite,tid)+attempt
        random.seed(key)
        np.random.seed(key)
        env.seed(key)
        env.reset()
        state = np.array(env.get_sim_state(),dtype=float)
        # Ignore clock and first nine robot coordinates when rejecting repeated layouts.
        layout = state[10:1+env.sim.model.nq]
        if not np.isfinite(state).all() or any(np.allclose(layout,np.asarray(v)[10:1+env.sim.model.nq],
                                                        rtol=0,atol=1.e-5) for v in [*official,*previous]):
            continue
        env.set_init_state(state)
        try:
            obs = settle(env)
        except RuntimeError:
            continue
        sim = env.sim.data
        if (env.check_success() or not np.isfinite(np.r_[sim.qpos,sim.qvel]).all()
                or np.max(np.abs(sim.qvel))>15 or
                any(sim.contact[i].dist<-.018 for i in range(sim.ncon))):
            continue
        return dict(seed=key,stream=stream,state=state.tolist(),sha=state_hash(state)),obs
    raise ValueError(f"No valid reset for {suite} {tid} {stream}")


def collect(env,obs,suite,stream):
    teacher = LiberoPolicyController(env,UniversalJEPAMPC(action_scale=.05,cem_samples=24,
                                                        cem_elites=5,cem_iters=2,horizon=4))
    teacher.reset()
    goals = teacher.subgoals
    initial = [geometry(env,g) for g in goals]
    bodies = [env.sim.model.body_id2name(int(i)) or "" for i in env.sim.model.geom_bodyid]
    rows = []
    for t in range(horizon(suite)-10):
        j = teacher.sg_idx
        if j>=len(goals):
            break
        p = extract_proprio9(obs)
        phase = teacher.phase
        a,meta = teacher.step(obs)
        a = np.clip(a,-1.,1.)
        goal = goals[j]
        pos = geometry(env,goal)["center"]
        if stream==383 and phase in ("transit","lift") and 4<=teacher.phase_t<11 and j==0:
            a[-1] = -1.
        rows.append(dict(j=j,p=p.tolist(),a=a.tolist(),phase=phase,
                         target=meta["target"].tolist(),pos=pos.tolist(),
                         complete=predicate(env,goal),touch=contacts(env,goal[1],bodies)))
        obs,_,done,_ = env.step(a)
        if done or env.check_success():
            break
    for k in range(10):
        env.step(np.array([0,0,0 if k<5 else .25,0,0,0,-1.]))
    return dict(rows=rows,goals=[dict(op=g[0],noun=y["noun"],center=y["center"].tolist(),
                dest=y["dest"].tolist(),final=predicate(env,g)) for g,y in zip(goals,initial)])


def main(mode,shard):
    train = mode=="train"
    dest = DATA if train else STARTS
    dest.mkdir(exist_ok=True,parents=True)
    jobs = [(s,t) for s in SUITES for t in (TRAIN[s] if train else range(10))]
    jobs.sort(key=lambda p:p[0]!="libero_10")
    for suite,tid in jobs[shard::4]:
        path = dest/f"{suite}_{tid}.json"
        if path.exists():
            continue
        if train and tid in HOLDOUT[suite]:
            raise ValueError("Holdout prompt")
        random.seed(3800)
        np.random.seed(3800)
        env,official,lang = scene(suite,tid)
        try:
            episodes,previous = [],[]
            for stream in (STREAMS if train else BLIND):
                record,obs = sample(env,official,stream,suite,tid,previous)
                previous.append(record["state"])
                if train:
                    record.update(collect(env,obs,suite,stream))
                episodes.append(record)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(language=lang,episodes=episodes),allow_nan=False))
            tmp.replace(path)
            print("progress",mode,suite,tid,[e["seed"] for e in episodes])
        finally:
            env.close()


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
