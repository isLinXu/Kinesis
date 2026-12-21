"""Re-execute training actions and record terminal predicate transitions."""
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v38 import (DATA,TRAIN,scene,settle,extract_proprio9,geometry,contacts,
                                  predicate,_parse_bddl_subgoals,state_hash)


def main(shard):
    jobs = [(s,i) for s,ids in TRAIN.items() for i in ids]
    out = DATA/"post"
    out.mkdir(exist_ok=True)
    for s,i in jobs[shard::3]:
        path = out/f"{s}_{i}.json"
        if path.exists():
            continue
        env,_,_ = scene(s,i)
        aug = []
        try:
            for ep in json.loads((DATA/path.name).read_text())["episodes"]:
                env.seed(ep["seed"])
                env.reset()
                env.set_init_state(np.array(ep["state"]))
                obs = settle(env)
                goals = _parse_bddl_subgoals(env)
                bodies = [env.sim.model.body_id2name(int(k)) or "" for k in env.sim.model.geom_bodyid]
                for row in ep["rows"]:
                    obs,_,_,_ = env.step(np.array(row["a"]))
                post = []
                for t in range(12):
                    action = np.array([0,0,0 if t<5 else .25,0,0,0,-1.])
                    for j,g in enumerate(goals):
                        post.append(dict(j=j,p=extract_proprio9(obs).tolist(),a=action.tolist(),
                            phase="retract",pos=geometry(env,g)["center"].tolist(),
                            complete=predicate(env,g),touch=contacts(env,g[1],bodies)))
                    obs,_,_,_ = env.step(action)
                aug.append(dict(rows=post,sha=state_hash(ep["state"])))
            path.write_text(json.dumps(aug,allow_nan=False))
            print("progress",s,i)
        finally:
            env.close()


if __name__=="__main__":
    main(int(sys.argv[1]))
