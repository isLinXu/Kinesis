"""Frozen rollout scenarios, including held-out geometry, reassignment and safe stops."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.episode import replay
from rua.goal_session import GoalSession

CN = "把红色放到右区；检查绿色；把蓝色放到左区"
EN = "Inspect blue + Inspect red + Inspect green; Move green to the left bin"
DEPENDENCY = "把红色放到左区；把绿色放到左区+把红色放到右区"
CUSTOM = {"red":["00111100","11111111","00111100","00111100","00111100",
                 "00111100","00111100","00111100","11111111","00111100"]}
LONG = "检查红色+检查绿色+检查蓝色；检查蓝色+检查红色；检查绿色；把蓝色放到左区+把红色放到右区"
CASES = [
    (731,CN,"miss",None,"verified"),
    (732,EN,None,None,"verified"),
    (733,DEPENDENCY,None,None,"verified"),
    (734,CN,"jam",None,"retry_exhausted"),
    (735,CN,"blind",None,"vision_lost"),
    (736,"检查红色；把红色移到右区",None,CUSTOM,"verified"),
    (9900,CN,"miss",None,"verified"),
    (9901,EN,"slip",None,"verified"),
    (9902,"把绿色放到左近区；把蓝色放到右近区",None,None,"verified"),
    (9903,LONG,"slip",None,"verified"),
    (9904,"把红色放到左区；把蓝色放到左区",None,None,"no_feasible_order"),
    (9905,"Inspect red + Inspect blue; Inspect green",None,None,"verified"),
]


def trial(case):
    import torch
    torch.set_num_threads(1)
    seed, text, fault, masks, expected = case
    s = GoalSession(seed,text,fault,masks=masks)
    r = s.run()
    trace = json.loads(json.dumps(r["episode"],allow_nan=False))
    review = replay(trace)["visual"]
    passed = (expected==r["reason"] and not r["motion_authorized"]
              and review["verified"]==r["success"] and review["completed"]==s.finished
              and s.actor.calls==r["steps"] and review["retries"]==s.retries
              and (expected!="verified" or (review["settled"] and s.finished==len(s.tasks)))
              and (fault not in ("miss","slip") or s.retries==1))
    if text==DEPENDENCY:
        passed = passed and [x["color"] for x in s.log if x["task"]=="checkpoint"]==["red","red","green"]
    print(seed,r["reason"],s.finished,s.retries,s.actor.calls,passed,flush=True)
    return dict(seed=seed,program=text,masks=masks,expected=expected,fault=fault,passed=passed,
                geometry="custom" if masks else "split" if seed>=9000 else "solid",
                review=review,network_calls=s.actor.calls,
                **{k:r[k] for k in ("success","reason","steps","completed","plan")})


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(trial,CASES))
    with args.output.open("x") as f:
        json.dump(rows,f,indent=2,ensure_ascii=False)
    if not all(r["passed"] for r in rows):
        sys.exit(1)
