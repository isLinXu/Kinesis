"""Replay three policies from each training start. Only matched prefixes train values."""
from pathlib import Path
import sys
import json
import random
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v42 import (scene,settle,state_hash,base,safe_register,spatial_v34,v34,
    _parse_bddl_subgoals,geometry,extract_proprio9,predicate,horizon,load,load38,load39,load41,Predictor)
from benchmarks.data_v37 import NoDetector
from benchmarks.tips_v42 import tips,side
from jepa_lab.protocol_v43 import DATA,MINE,FOCUS,BANK,MODEL,HOLDOUT
from jepa_lab.recovery_v43 import Protected,refine


def reduce_friction(sim,bodies,targets,factor):
    # MuJoCo may use the larger coefficient, so scale both sides.
    chosen = [i for i,b in enumerate(bodies) if side(b) is not None or b.startswith(tuple(targets))]
    sim.model.geom_friction[chosen,0] *= factor
    return len(chosen)


def rollout(env,ep,s,lang,bank,predictor,network,old,committee,physics,mode):
    key = ep["seed"]
    random.seed(key)
    np.random.seed(key)
    torch.manual_seed(key)
    env.seed(key)
    env.reset()
    env.set_init_state(np.array(ep["state"]))
    obs = settle(env)
    ctrl = Protected(bank,lang,"full",None,NoDetector(),predictor,network,horizon(s)-10,old,
                     committees=committee,physics=physics)
    ctrl.start_views(base.views(env,"full",None))
    goals = _parse_bddl_subgoals(env)
    bodies = [env.sim.model.body_id2name(int(i)) or "" for i in env.sim.model.geom_bodyid]
    stream = ep["stream"]
    if stream in (461,463):
        reduce_friction(env.sim,bodies,[g[1] for g in goals if g[0] in ("in","on")],.22 if stream==461 else .42)
    events = {}
    trigger = None
    samples = []
    for t in range(horizon(s)-10):
        j,phase,age = ctrl.slot,ctrl.phase,ctrl.age
        p = extract_proprio9(obs)
        x = ctrl.observe43(p)
        pose = ctrl.initial[j]
        ims = base.views(env,"full",None) if ctrl.needs_views() else None
        if stream==462 and phase=="carry" and age==3 and trigger is None:
            trigger = t
        if phase in ("lift","carry"):
            samples.append([x.tolist(),tips(env.sim,bodies,goals[j][1])])
        a = ctrl.control(p,ims,None)
        carry = phase=="carry" and ctrl.phase=="carry" and age>=7 and not ctrl.attempts and ctrl.allowed(80)
        skill = phase in ("insert","push") if "microwave" in lang else phase in ("place","release","retract")
        if carry and "recover" not in events:
            events["recover"] = [t,j,state_hash(env.get_sim_state()),x.tolist()]
            if mode=="recover":
                a = ctrl.recover43(p)
        if skill and j==ctrl.slot and ctrl.ops[j] in ("in","on"):
            if "skill" not in events:
                events["skill"] = [t,j,state_hash(env.get_sim_state()),x.tolist()]
            if mode=="skill":
                a = refine(a,phase,age,p,pose,ctrl.offset)
        if trigger is not None and 0<=t-trigger<4:
            a = a.copy()
            a[-1] = -1.
        obs,_,stop,_ = env.step(a)
        if stop or ctrl.phase=="done" or env.check_success():
            break
    first = bool(env.check_success())
    checks = []
    for k in range(10):
        env.step(np.array([0,0,0 if k<5 else .25,0,0,0,-1.]))
        checks.append([predicate(env,g) for g in goals])
    depth = None
    if "microwave" in lang:
        obj = geometry(env,goals[0])
        depth = float(np.linalg.norm(obj["center"]-obj["dest"]))
    return dict(distance=depth,events=events,steps=t+1,first=first,checks=checks,samples=samples if mode=="hold" else [])


def collect(env,ep,*args):
    friction = env.sim.model.geom_friction.copy()
    runs = {}
    try:
        for mode in ("hold","recover","skill"):
            env.sim.model.geom_friction[:] = friction
            runs[mode] = rollout(env,ep,*args,mode)
    finally:
        env.sim.model.geom_friction[:] = friction
    return dict(stream=ep["stream"],sha=ep["sha"],runs=runs)


@torch.no_grad()
def main(shard,repair=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spatial_v34.register = v34.register = safe_register
    bank = base.unpack(torch.load(BANK,weights_only=True))
    predictor,network,old = Predictor(MODEL),load(2),load38()
    committee,physics = load39(),load41()
    out = DATA/"mined"
    out.mkdir(exist_ok=True)
    jobs = [(s,i) for s,ids in FOCUS.items() for i in ids]
    for s,i in jobs[shard::4]:
        path = out/f"{s}_{i}.json"
        if repair:
            if not path.exists():
                continue
            results = json.loads(path.read_text())
            def mismatch(e):
                runs = e["runs"]
                return any(runs["hold"]["events"].get(m)!=runs[m]["events"].get(m) for m in ("recover","skill"))
            if not any(map(mismatch,results)):
                continue
            data = json.loads((DATA/path.name).read_text())
            for record,ep in zip(results,data["episodes"]):
                if not mismatch(record):
                    continue
                for mode in record["runs"]:
                    key = ep["seed"]
                    random.seed(key)
                    np.random.seed(key)
                    torch.manual_seed(key)
                    env,_,lang = scene(s,i)
                    try:
                        record["runs"][mode] = rollout(env,ep,s,lang,bank,predictor,network,old,committee,physics,mode)
                    finally:
                        env.close()
                record["fresh"] = True
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results,allow_nan=False))
            tmp.replace(path)
            print("progress",s,i,sum(map(mismatch,results)))
            continue
        if path.exists():
            continue
        data = json.loads((DATA/path.name).read_text())
        env,_,lang = scene(s,i)
        try:
            if lang!=data["language"] or i in HOLDOUT[s]:
                raise ValueError("Training prompt mismatch")
            results = [collect(env,e,s,lang,bank,predictor,network,old,committee,physics) for e in data["episodes"]
                       if e["stream"] in MINE]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results,allow_nan=False))
            tmp.replace(path)
            print("progress",s,i,[len(e["runs"]["hold"]["samples"]) for e in results])
        finally:
            env.close()


if __name__=="__main__":
    main(int(sys.argv[1]),"--repair" in sys.argv)
