"""On-policy hard examples from independent training layouts, never blind records."""
from pathlib import Path
import json
import sys
import cv2
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v38 import (base,scene,settle,_parse_bddl_subgoals,geometry,contacts,predicate,
    spatial_v34,v34,safe_register,Hierarchy,load,load38,Predictor,horizon,extract_proprio9)
from benchmarks.data_v37 import NoDetector
from jepa_lab.protocol_v39 import DATA,FOCUS,MINE,BANK,MODEL,HOLDOUT
from jepa_lab.models_v38 import state
from jepa_lab.train_v38 import label


def rollout(env,ep,s,lang,bank,predictor,network,old):
    env.seed(ep["seed"])
    env.reset()
    env.set_init_state(np.array(ep["state"]))
    obs = settle(env)
    ctrl = Hierarchy(bank,lang,"no_mpc",None,NoDetector(),predictor,network,horizon(s)-10,old)
    ctrl.start_views(base.views(env,"full",None))
    goals = _parse_bddl_subgoals(env)
    bodies = [env.sim.model.body_id2name(int(i)) or "" for i in env.sim.model.geom_bodyid]
    held = set()
    frames = []
    trigger = None
    for t in range(horizon(s)-10):
        j,phase = ctrl.slot,ctrl.phase
        g = goals[j]
        tr,pose = ctrl.tracks[j],ctrl.initial[j]
        p = extract_proprio9(obs)
        x = state(p,ctrl.hist[-1] if ctrl.hist else p,pose["center"],pose["dest"],
                  tr.pos,phase,ctrl.ops[j])
        pos = geometry(env,g)["center"]
        touch = contacts(env,g[1],bodies)
        done = predicate(env,g)
        if done is not None and phase!="done":
            frames.append((x.tolist(),dict(phase=phase,complete=done,touch=touch),j,j in held))
        if touch[0] and phase in ("lift","carry"):
            held.add(j)
        ims = base.views(env,"full",None) if ctrl.needs_views() else None
        a = ctrl.control(p,ims,None)
        if ep["stream"]==MINE[1]:
            if trigger is None and phase=="carry" and ctrl.age==4:
                trigger = t
            if trigger is not None and t-trigger<8:
                a = a.copy()
                a[-1] = -1
        obs,_,stop,_ = env.step(a)
        if done is not None and phase!="done":
            q = extract_proprio9(obs)
            delta = np.r_[q[:3]-p[:3],geometry(env,g)["center"]-pos,
                          abs(q[7]-q[8])-abs(p[7]-p[8])]/.01
            frames[-1] += (a.tolist(),delta.tolist())
        if stop or ctrl.phase=="done":
            break
    for k in range(10):
        env.step(np.array([0,0,0 if k<5 else .25,0,0,0,-1.]))
    final = [predicate(env,g) for g in goals]
    rows = [[x,a,d,float(r["complete"]),label(r,dict(op=goals[j][0],final=final[j]),carry)]
            for x,r,j,carry,a,d in frames]
    return dict(stream=ep["stream"],sha=ep["sha"],rows=rows)


@torch.no_grad()
def main(shard):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spatial_v34.register = v34.register = safe_register
    bank = base.unpack(torch.load(BANK,weights_only=True))
    predictor,network,old = Predictor(MODEL),load(2),load38()
    out = DATA/"mined"
    out.mkdir(exist_ok=True)
    jobs = [(s,i) for s,ids in FOCUS.items() for i in ids]
    for s,i in jobs[shard::3]:
        path = out/f"{s}_{i}.json"
        if path.exists():
            continue
        data = json.loads((DATA/path.name).read_text())
        env,_,lang = scene(s,i)
        try:
            if lang!=data["language"] or i in HOLDOUT[s]:
                raise ValueError("Training prompt mismatch")
            results = [rollout(env,e,s,lang,bank,predictor,network,old) for e in data["episodes"]
                       if e["stream"] in MINE]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results,allow_nan=False))
            tmp.replace(path)
            print("progress",s,i,[len(e["rows"]) for e in results])
        finally:
            env.close()


if __name__=="__main__":
    main(int(sys.argv[1]))
