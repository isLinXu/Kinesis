"""Train from first actionable alarms in fresh paired environments."""
import json
from pathlib import Path
import random
import sys
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v43 import (scene,settle,state_hash,base,safe_register,spatial_v34,v34,
    _parse_bddl_subgoals,extract_proprio9,predicate,horizon,load,load38,load39,load41,
    Predictor,load43,image,reduce_friction,tips)
from jepa_lab.protocol_v44 import DATA,MINE,FOCUS,BANK,MODEL,HOLDOUT
from jepa_lab.v44 import Lifecycle


def rollout(s,i,ep,language,models,mode,extra=False):
    key = ep["seed"]
    random.seed(key)
    np.random.seed(key)
    torch.manual_seed(key)
    env,_,lang = scene(s,i)
    try:
        if lang!=language or i in HOLDOUT[s]:
            raise ValueError("Invalid training prompt")
        env.seed(key)
        env.reset()
        env.set_init_state(np.array(ep["state"]))
        obs = settle(env)
        bank,visual,detector,predictor,network,old,committee,physics,values = models
        ctrl = Lifecycle(bank,lang,"full",visual,detector,predictor,network,horizon(s)-10,old,
                         committees=committee,physics=physics,values=values,mode="full",experiment=mode)
        ctrl.start_views(base.views(env,"full",None))
        goals = _parse_bddl_subgoals(env)
        bodies = [env.sim.model.body_id2name(int(k)) or "" for k in env.sim.model.geom_bodyid]
        stream = ep["stream"]
        if stream in (481,484):
            reduce_friction(env.sim,bodies,[g[1] for g in goals if g[0] in ("in","on")],.24)
        trigger = event = None
        forced = {482:5,483:6,484:2,485:4}.get(stream,0)
        if extra:
            forced = 8
        for t in range(10,horizon(s)):
            phase,j = ctrl.phase,ctrl.slot
            ims = base.views(env,"full",None) if ctrl.needs_views() else None
            dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128)) if ctrl.need_gate() else None
            lifting = stream==482 or (stream==485 and i%2==0)
            if extra:
                lifting = stream==481
            if trigger is None and forced and phase==("lift" if lifting else "carry") and ctrl.age==((4 if lifting else 5) if extra else (6 if lifting else 3)):
                trigger = t
            a = ctrl.control(extract_proprio9(obs),ims,dual)
            if ctrl.events44 and event is None:
                event = [state_hash(env.get_sim_state()),*ctrl.events44[0][:4],tips(env.sim,bodies,goals[j][1])]
            if trigger is not None and t-trigger<forced:
                a = a.copy()
                a[-1] = -1.
            obs,_,stop,_ = env.step(a)
            if stop or env.check_success():
                break
        first = bool(env.check_success())
        checks = []
        for k in range(10):
            env.step(np.array([0,0,0 if k<5 else .25,0,0,0,-1.]))
            checks.append([predicate(env,g) for g in goals])
        return dict(event=event,trigger=trigger,steps=t+1,first=first,checks=checks,distance=None)
    finally:
        env.close()


@torch.no_grad()
def main(shard,extra=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spatial_v34.register = v34.register = safe_register
    lab = base.Lab()
    models = (torch.load(BANK,weights_only=True),base.VisualGate(lab,base.load(2,lab)),base.Grounder(),
              Predictor(MODEL),load(2),load38(),load39(),load41(),load43())
    models = (base.unpack(models[0]),*models[1:])
    out = DATA/("extra" if extra else "mined")
    out.mkdir(exist_ok=True)
    jobs = [(s,i) for s,ids in FOCUS.items() for i in ids]
    for s,i in jobs[shard::4]:
        path = out/f"{s}_{i}.json"
        if path.exists():
            continue
        data = json.loads((DATA/path.name).read_text())
        rows = []
        for ep in data["episodes"]:
            if ep["stream"] not in ((480,481,484) if extra else MINE):
                continue
            args = (s,i,ep,data["language"],models)
            hold = rollout(*args,"hold",extra)
            recover = rollout(*args,"recover",extra) if hold["event"] else None
            rows.append(dict(stream=ep["stream"],sha=ep["sha"],hold=hold,recover=recover))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(path)
        print("progress",s,i,sum(bool(r["recover"]) for r in rows))


if __name__=="__main__":
    main(int(sys.argv[1]),"--extra" in sys.argv)
