"""Rotation-equivariant behavior cloning and batch Q iteration on observed options."""
from pathlib import Path
import json
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase17"
STAGES = "approach lower close lift carry place release retreat clear_view settle".split()


def basis(stage,delta):
    limit = .014 if stage in ("lift","carry","place") else .017
    d = np.linalg.norm(delta)
    # Shared radial basis for all three axes preserves frame equivariance.
    return np.minimum(d/limit*np.array([.2,.45,.7,1.,1.5]),1.),limit


def fit(demos):
    samples,transitions = [],{}
    def add(state,act,reward,next_state=None):
        transitions.setdefault((state,str(act)),[]).append((reward,next_state))
    for d in demos:
        steps = d["steps"]
        obstacle = next((t for t,c in d["views"] if c is not None),None)
        outcome = 1 if d["success"] else -1
        policy = d["skill"]
        end = obstacle if obstacle is not None else len(steps)
        add("observe",policy["period"],-.0005*end,"blocked" if obstacle is not None else
            "finish" if d["success"] else "failed")
        if obstacle is not None:
            add("blocked",policy["overpass"],-.0005*(len(steps)-end),"finish" if outcome>0 else "failed")
        add("finish" if outcome>0 else "failed","stop",outcome)
        if outcome<0:
            continue
        pos = [0,-.02,.30]
        for stage,goal,after,cmd in steps:
            delta = np.subtract(goal,pos)
            b,limit = basis(stage,delta)
            unit = delta/max(np.linalg.norm(delta),1e-10)
            samples.append((b,unit@cmd[:3]/limit,STAGES.index(stage),cmd[3]))
            pos = after
    q = {key:0. for key in transitions}
    for _ in range(3):  # longest option chain in this acyclic process
        value = {s:max(q[k] for k in q if k[0]==s) for s,_ in q}
        q = {k:float(np.mean([r+.98*value.get(s,0.) for r,s in rows]))
             for k,rows in transitions.items()}
    def best(state):
        return max((k for k in q if k[0]==state),key=q.get)[1]
    x,y,stage,g = map(np.asarray,zip(*samples))
    w = np.linalg.lstsq(x,y,rcond=None)[0]
    if len(set(stage))!=len(STAGES):
        raise ValueError("incomplete demonstrations")
    return dict(speed=w.tolist(),fingers=[float(g[stage==i].mean()) for i in range(len(STAGES))],
                skill=dict(period=int(best("observe")),overpass=float(best("blocked"))),
                values={s+"/"+a:v for (s,a),v in q.items()},samples=len(samples),
                seeds=sorted(set(d["seed"] for d in demos)))


def act(policy,stage,goal,pos):
    delta = np.subtract(goal,pos)
    b,limit = basis(stage,delta)
    speed = np.clip(b@policy["speed"],0.,1.)*limit
    move = delta*(speed/max(np.linalg.norm(delta),1e-10))
    return move,float(np.sign(policy["fingers"][STAGES.index(stage)]))


if __name__=="__main__":
    import sys
    policy = fit(json.loads(Path(sys.argv[1]).read_text()))
    with open(sys.argv[2],"x") as out:
        json.dump(policy,out,indent=2,allow_nan=False)
