"""Collect action-conditioned force labels and behavior transitions from training resets only."""
import json
from pathlib import Path
import sys
import cv2
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v39 import (base,scene,settle,_parse_bddl_subgoals,contacts,predicate,
    spatial_v34,v34,safe_register,Adaptive,load,load38,load39,Predictor,horizon,extract_proprio9)
from benchmarks.data_v37 import NoDetector
from jepa_lab.protocol_v42 import DATA,FOCUS,MINE,BANK,MODEL,HOLDOUT
from jepa_lab.models_v38 import state

from jepa_lab.contact_v40 import GAINS
from benchmarks.wrench_v41 import local_wrench
from benchmarks.tips_v42 import tips


def rollout(env,ep,s,lang,bank,predictor,network,old,committee):
    env.seed(ep["seed"])
    env.reset()
    env.set_init_state(np.array(ep["state"]))
    obs = settle(env)
    ctrl = Adaptive(bank,lang,"full",None,NoDetector(),predictor,network,horizon(s)-10,old,
                    committees=committee)
    ctrl.start_views(base.views(env,"full",None))
    goals = _parse_bddl_subgoals(env)
    bodies = [env.sim.model.body_id2name(int(i)) or "" for i in env.sim.model.geom_bodyid]
    rng = np.random.default_rng(ep["seed"])
    rows = []
    trigger = None
    for t in range(horizon(s)-10):
        j,phase = ctrl.slot,ctrl.phase
        g = goals[j]
        pose = ctrl.initial[j]
        p = extract_proprio9(obs)
        x = state(p,ctrl.hist[-1] if ctrl.hist else p,pose["center"],pose["dest"],
                  ctrl.tracks[j].pos,phase,ctrl.ops[j])
        before = predicate(env,g)
        grip = contacts(env,g[1],bodies)[0]
        ims = base.views(env,"full",None) if ctrl.needs_views() else None
        a = ctrl.control(p,ims,None).copy()
        boundary = j!=ctrl.slot or ctrl.phase=="done"
        simscore = None
        if boundary:
            view = ims if ims is not None else base.views(env,"full",None)
            simscore = ctrl.tracks[j].recheck(view)
        k = 0 if ep["stream"] in (MINE[0],MINE[-1]) else int(rng.integers(3))
        a[:3] = np.clip(a[:3]*GAINS[k],-1,1)
        if ep["stream"] in (MINE[1],MINE[3]) and trigger is None and phase=="carry" and ctrl.age==4:
            trigger = t
        forced = trigger is not None and t-trigger<(8 if ep["stream"]==MINE[1] else 5)
        if forced:
            a[-1] = -1
        obs,_,stop,_ = env.step(a)
        wrench = local_wrench(env.sim,bodies,extract_proprio9(obs))
        fingers = tips(env.sim,bodies,g[1])
        after = predicate(env,g)
        touch,support = contacts(env,g[1],bodies)
        rows.append(dict(x=x.tolist(),a=a.tolist(),k=k,j=j,phase=phase,tips=fingers,wrench=wrench.tolist(),forced=forced,
                         op=ctrl.ops[j],quat=p[3:7].tolist(),review=simscore,verdict=ctrl.verdict,
                         grip=grip,touch=touch,support=support,before=before,after=after))
        if stop or ctrl.phase=="done":
            break
    post = []
    tail = []
    for k in range(10):
        env.step(np.array([0,0,0 if k<5 else .25,0,0,0,-1.]))
        tail.append([predicate(env,g) for g in goals])
        post.append(bool(env.check_success()))
    return dict(language=lang,stream=ep["stream"],sha=ep["sha"],rows=rows,tail=tail,stable=all(post),
                final=[predicate(env,g) for g in goals])


@torch.no_grad()
def main(shard):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spatial_v34.register = v34.register = safe_register
    bank = base.unpack(torch.load(BANK,weights_only=True))
    predictor,network,old = Predictor(MODEL),load(2),load38()
    committee = load39()
    out = DATA/"mined"
    out.mkdir(exist_ok=True)
    jobs = [(s,i) for s,ids in FOCUS.items() for i in ids]
    for s,i in jobs[shard::4]:
        path = out/f"{s}_{i}.json"
        if path.exists():
            continue
        data = json.loads((DATA/path.name).read_text())
        env,_,lang = scene(s,i)
        try:
            if lang!=data["language"] or i in HOLDOUT[s]:
                raise ValueError("Training prompt mismatch")
            results = [rollout(env,e,s,lang,bank,predictor,network,old,committee) for e in data["episodes"]
                       if e["stream"] in MINE]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(results,allow_nan=False))
            tmp.replace(path)
            print("progress",s,i,[len(e["rows"]) for e in results])
        finally:
            env.close()


if __name__=="__main__":
    main(int(sys.argv[1]))
