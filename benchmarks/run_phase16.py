"""VLA failures, bounded skill repair and transfer trials."""
import sys
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.transition_bank import TransitionBank
from rua.vla_task import run_vla, BASE
from rua.vla_policy import DEFAULT


def trial(seed,fault,skill,prompt=DEFAULT):
    w = TransitionBank.load(ROOT/"benchmarks/results/phase9/next/bank.json").weights()
    r = run_vla(seed,prompt,w,fault=fault,skill=skill)
    print(seed,fault,r["reason"],r["steps"],r["settled"],r["clearance"],r["relocks"],
          r["stages"][-1]["stage"],flush=True)
    return r


def evaluate(args):
    from rua.episode import replay
    r = trial(*args)
    audit = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    failure = None
    if not r["success"]:
        failure = dict(phase=r["stages"][-1]["stage"],tick=r["steps"],
                       obstacle=r["views"][-1]["obstacle"],target=r["stages"][-1]["goal"])
    return dict(verified=audit["verified"],frames=audit["frames"],failure=failure,
                detour=any(e["task"]=="overpass" for e in r["plan"]),plan=r["plan"],
                **{k:r[k] for k in ("seed","fault","prompt","skill","steps","reason","success",
                                    "settled","motion_authorized","relocks","clearance")})


def train(pool,start=160000,previous=None):
    from rua.vla_learning import propose,gate,selected
    if start%4 or not 0<=start<999992:
        raise ValueError("start must be a multiple of four within the scene bank")
    if previous:
        selected(previous)
        seen = {r["seed"] for r in previous["failures"]+previous["pairs"]}
        if seen & {start,start+5,start+7}:
            raise ValueError("duplicate scene in skill history")
    failures = list(pool.map(evaluate,[(start,"obstacle",BASE,DEFAULT)]))
    if previous:
        failures = previous["failures"]+failures
    candidate = propose(failures)
    jobs = [(seed,fault,skill,prompt) for seed,prompt in
            [(start+5,"请帮我把蓝色条块放去右侧"),(start+7,"move the red piece to the left")]
            for fault in (None,"combined") for skill in (BASE,candidate)]
    pairs = list(pool.map(evaluate,jobs))
    if previous:
        pairs = previous["pairs"]+pairs
    return dict(failures=failures,pairs=pairs,selected=gate(failures,pairs))


if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--train",action="store_true")
    p.add_argument("--previous",type=Path)
    p.add_argument("--start",type=int,default=160000)
    p.add_argument("--workers",type=int,default=5)
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        if a.train:
            data = train(pool,a.start,json.loads(a.previous.read_text()) if a.previous else None)
        else:
            prompts = ["劳驾把红的那根搬到右手边","Please transfer the green one to the left",
                       "绿色这块，麻烦送去B区","Can you put the red block in bin A?"]
            jobs = [(161000+i,f,None,prompt) for i,prompt in enumerate(prompts)
                    for f in (None,"shift","obstacle","combined","blind")]
            data = list(pool.map(evaluate,jobs))
    with a.out.open("x") as out:
        json.dump(data,out,allow_nan=False,ensure_ascii=False,indent=2)
