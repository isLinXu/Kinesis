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
from jepa_lab.protocol_v46 import DATA,MINE,FOCUS,BANK,MODEL,HOLDOUT,NATURAL,TARGETS,STARTS
from jepa_lab.evidence_v45 import Evidence
from benchmarks.run_v44 import load42,DropAudit,geometry


def rollout(s,i,ep,language,models,at=None):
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
        bank,visual,detector,predictor,network,old,committee,physics,values,loads = models
        ctrl = Evidence(bank,lang,"full",visual,detector,predictor,network,horizon(s)-10,old,
                         committees=committee,physics=physics,values=values,tips45=loads)
        ctrl.start_views(base.views(env,"full",None))
        goals = _parse_bddl_subgoals(env)
        bodies = [env.sim.model.body_id2name(int(k)) or "" for k in env.sim.model.geom_bodyid]
        stream = ep["stream"]
        factor = {541:.09,542:.025,546:.1,547:.16}.get(stream)
        if factor:
            reduce_friction(env.sim,bodies,[g[1] for g in goals if g[0] in ("in","on")],factor)
        heights = [geometry(env,g)["center"][2] for g in goals]
        audit = DropAudit()
        samples = []
        trigger = event = None
        forced = {543:5,544:7,545:9,546:6 if i%2 else 0,547:8 if i%2==0 else 0}.get(stream,0)
        for t in range(10,horizon(s)):
            phase,j = ctrl.phase,ctrl.slot
            ims = base.views(env,"full",None) if ctrl.needs_views() else None
            dual = (image(env,size=128),image(env,"robot0_eye_in_hand",128)) if ctrl.need_gate() else None
            lifting = stream==544 or (stream==547 and i%4==0)
            if trigger is None and forced and phase==("lift" if lifting else "carry") and ctrl.age==(7 if lifting else 3):
                trigger = t
            p = extract_proprio9(obs)
            a = ctrl.control(p,ims,dual)
            if ctrl.sample45 is not None:
                finger = tips(env.sim,bodies,goals[j][1])
                point = geometry(env,goals[j])["center"]
                audit.step(t,phase,finger,point-p[:3],point[2]-heights[j]>.025)
                held = bool(min(finger[:2])>.1)
                lost = audit.drop is not None and audit.reacquired is None
                row = [t,j,phase,ctrl.sample45.tolist(),held,lost,ctrl.streak,
                       ctrl.candidate,state_hash(env.get_sim_state()),finger]
                samples.append(row)
                if t==at:
                    if not ctrl.candidate:
                        raise ValueError("Unmatched decision")
                    event = row
                    a = ctrl.recover43(p)
            else:
                audit = DropAudit()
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
        return dict(samples=samples if at is None else [],event=event,trigger=trigger,steps=t+1,first=first,checks=checks,distance=None)
    finally:
        env.close()


@torch.no_grad()
def main(shard,natural=False):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spatial_v34.register = v34.register = safe_register
    lab = base.Lab()
    models = (torch.load(BANK,weights_only=True),base.VisualGate(lab,base.load(2,lab)),base.Grounder(),
              Predictor(MODEL),load(2),load38(),load39(),load41(),load43(),load42())
    models = (base.unpack(models[0]),*models[1:])
    out = DATA/("natural" if natural else "mined")
    out.mkdir(exist_ok=True)
    jobs = [(s,i) for s,ids in FOCUS.items() for i in ids]
    for s,i in (TARGETS if natural else jobs)[shard::4]:
        path = out/f"{s}_{i}.json"
        if path.exists():
            continue
        data = json.loads((DATA/path.name).read_text())
        if natural:
            from benchmarks.data_v46 import prior,sample
            exclude = list(prior(path.name))+[r["state"] for r in data["episodes"]]
            exclude.extend(r["state"] for r in json.loads((STARTS/path.name).read_text())["episodes"])
            env,pool,_ = scene(s,i)
            try:
                data["episodes"] = []
                for stream in NATURAL:
                    record,_ = sample(env,pool,stream,s,i,exclude)
                    exclude.append(record["state"])
                    data["episodes"].append(record)
            finally:
                env.close()
            (out/("source_"+path.name)).write_text(json.dumps(data,allow_nan=False))
        rows = []
        for ep in data["episodes"]:
            if ep["stream"] not in (NATURAL if natural else MINE):
                continue
            args = (s,i,ep,data["language"],models)
            hold = rollout(*args)
            onset = hold["trigger"]
            candidates = [r for r in hold["samples"] if r[7] and (onset is None or r[0]>onset)]
            # Prefer independently separated loads, then false alarms and
            # firmly held objects with unusually large visual residuals.
            target = next((r for r in candidates if r[5] and r[6]>=3),None)
            if target is None:
                target = next((r for r in candidates if r[5]),None)
            if not natural and target is None:
                target = next((r for r in candidates if r[6]>=3),None)
            if not natural and target is None:
                target = max((r for r in candidates if r[4] and r[2]=="carry"),
                             key=lambda r:r[3][17],default=None)
            hold["event"] = target
            recover = rollout(*args,target[0]) if target else None
            rows.append(dict(stream=ep["stream"],sha=ep["sha"],hold=hold,recover=recover))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows,allow_nan=False))
        tmp.replace(path)
        print("progress",s,i,sum(bool(r["recover"]) for r in rows))


if __name__=="__main__":
    main(int(sys.argv[1]),"--natural" in sys.argv)
