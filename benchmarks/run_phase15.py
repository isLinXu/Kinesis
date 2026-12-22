"""Replayed skill evolution and held-out semantic manipulation."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase14 import models,LiftHorizon
from rua.semantic_task import run_semantic
from rua.semantic import DEFAULT
from rua.episode import replay


def trial(seed,fault,schedule,prompt=DEFAULT):
    params = models()
    params["contact"] = LiftHorizon.load(ROOT/"benchmarks/results/phase12/course/candidate.json")
    r = run_semantic(seed,prompt,**params,fault=fault,schedule=schedule)
    print(seed,fault,schedule,r["reason"],r["steps"],r["settled"],r["corrections"],flush=True)
    return r


def evaluate(job):
    r = trial(*job)
    audit = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    return dict(verified=audit["verified"],**{k:r[k] for k in
        ("seed","fault","prompt","schedule","success","reason","steps","settled","corrections","motion_authorized","plan")})


def evolve(pool):
    from rua.skill_evolution import mutate,decide
    parent,history,cache = [],[],{}
    for faults in ((None,"early"),(None,"early","late","twice"),(None,"early","late","twice")):
        child = mutate(parent)
        jobs = [(seed,f,tuple(s),DEFAULT) for seed in (910010,910011) for f in faults for s in (parent,child)]
        missing = [j for j in jobs if j not in cache]
        cache.update(zip(missing,pool.map(evaluate,[(i,f,list(s),p) for i,f,s,p in missing])))
        chosen = decide(parent,child,[cache[j] for j in jobs])
        history.append(dict(parent=parent,candidate=child,selected=chosen,faults=faults))
        if chosen==parent:
            break
        parent = chosen
    return dict(schedule=parent,history=history,evidence=list(cache.values()))


if __name__=="__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--train",action="store_true")
    p.add_argument("--workers",type=int,default=5)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.train:
            results = evolve(pool)
        else:
            prompts = [DEFAULT,"把红色长板放在蓝色圆柱右侧","请把圆柱移到长板的前面","让红色长板靠近蓝色圆柱"]
            results = list(pool.map(evaluate,[(920000+i,f,None,prompt) for i,prompt in enumerate(prompts)
                                              for f in (None,"early","late","twice","blind")]))
    with args.out.open("x") as out:
        json.dump(results,out,indent=2,ensure_ascii=False,allow_nan=False)
