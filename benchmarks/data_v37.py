"""Two rounds of on-policy simulator data with privileged supervision only."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
import cv2

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v36 import (base, scene, image, settle, geometry, state_hash, horizon,
    extract_proprio9, _parse_bddl_subgoals, LearnedServo, Predictor, safe_register, spatial_v34, v34)
from jepa_lab.protocol_v37 import TASKS, ROUNDS, DATA, BANK, MODEL, checkpoint
from jepa_lab.features_v37 import features, rotvec
from benchmarks.official.suite_libero import _get_body_geom_stats
from jepa_lab.protocol_v33 import digest


class NoDetector:
    def detect(self,*args):
        return []


def contacts(env,src,bodies):
    grip,support = False,False
    for i in range(env.sim.data.ncon):
        c = env.sim.data.contact[i]
        a,b = bodies[c.geom1],bodies[c.geom2]
        if b.startswith(src):
            a,b = b,a
        if a.startswith(src) and not b.startswith(src):
            if b.startswith(("gripper","robot")):
                grip = True
            elif abs(c.frame[2])>.5:
                support = True
    return int(grip),int(support)


def predicate(env,goal):
    for g in env.env.parsed_problem["goal_state"]:
        if tuple(g[1:])==tuple(v for v in goal[1:] if v is not None) and g[0].lower()==goal[0]:
            return bool(env.env._eval_predicate(g))
    return None


def rollout(env,state,lang,suite,init,bank,predictor,model):
    env.seed(37000+init)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    if model is None:
        ctrl = LearnedServo(bank,lang,"full",None,NoDetector(),predictor)
    else:
        from jepa_lab.v37 import DynamicServo
        ctrl = DynamicServo(bank,lang,"full",None,NoDetector(),predictor,model,horizon(suite)-10)
    ctrl.start_views(base.views(env,"full",None))
    goals = _parse_bddl_subgoals(env)
    bodies = [env.sim.model.body_id2name(int(i)) or "" for i in env.sim.model.geom_bodyid]
    rows,outcomes = [],[]
    for t in range(horizon(suite)-10):
        p = extract_proprio9(obs)
        j = ctrl.slot
        goal = goals[j]
        phase = ctrl.phase
        if t%3==0 or phase in ("place","retract","release","retry"):
            gt = geometry(env,goal)
            tr = ctrl.tracks[j]
            grip,support = contacts(env,goal[1],bodies)
            bottom = gt["center"][2]
            if goal[0] in ("on","in"):
                bottom = _get_body_geom_stats(env.sim,goal[1])[0][2]
            correction = gt["grasp"]-ctrl.pose["grasp"]
            rows.append(dict(t=t,j=j,phase=phase,x=features(ctrl,p).tolist(),
                             pose=np.r_[gt["center"]-tr.pos,rotvec(gt["rot"]@tr.rot.T)].tolist(),
                             contact=[grip,support],gap=float(bottom-gt["dest"][2]),
                             offset=correction.tolist(),done=predicate(env,goal)))
        ims = base.views(env,"full",None) if ctrl.needs_views() else None
        a = ctrl.control(p,ims,None)
        # Deliberately induce loss on a subset of training carries.
        if init in (4,5) and phase=="carry" and 3<=ctrl.age<11 and j==0:
            a = a.copy()
            a[-1] = -1.
        obs,_,_,_ = env.step(a)
        outcomes.append([predicate(env,g) for g in goals])
        if ctrl.phase=="done" or env.check_success():
            break
    for t in range(10):
        env.step(np.array([0,0,0 if t<5 else .25,0,0,0,-1.]))
        outcomes.append([predicate(env,g) for g in goals])
    for row in rows:
        j,t = row["j"],row["t"]
        row["stable"] = all(y[j] for y in outcomes[t+5:t+10])
        row["failed"] = not outcomes[-1][j]
    return dict(state=state_hash(state),init=init,language=lang,rows=rows,final=outcomes[-1])


@torch.no_grad()
def main(round_id,shard):
    spatial_v34.register = v34.register = safe_register
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    DATA.mkdir(parents=True,exist_ok=True)
    bank = base.unpack(torch.load(BANK,weights_only=True))
    predictor = Predictor(MODEL)
    model = None
    if round_id==2:
        from jepa_lab.v37 import load
        model = load(1)
    jobs = [(s,i) for s,ids in TASKS.items() for i in ids]
    for s,i in jobs[shard::4]:
        path = DATA/f"r{round_id}_{s}_{i}.json"
        if path.exists():
            continue
        env,states,lang = scene(s,i)
        try:
            results = [rollout(env,states[k],lang,s,k,bank,predictor,model) for k in ROUNDS[round_id-1]]
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(rows=results,parent=digest(checkpoint(1)) if model else None),
                                      allow_nan=False))
            tmp.replace(path)
            print("progress",s,i,[e["final"] for e in results])
        finally:
            env.close()


if __name__=="__main__":
    main(int(sys.argv[1]),int(sys.argv[2]))
