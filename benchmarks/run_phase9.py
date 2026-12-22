"""Paired simulations for visual MPC and continual calibration."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_pick import run_scene, predictor
from rua.horizon import rollout_errors
from rua.transition_bank import TransitionBank, statistics


def trial(args):
    seed,selection,mode,fault,weights = args
    r,samples = run_scene(seed,selection,mode=mode,weights=weights,fault=fault,clutter=True)
    summary = {k:v for k,v in r.items() if k not in ("views","stages","motion_authorized")}
    summary.update(frames=len(r["views"]),forecast=rollout_errors(predictor(),samples,weights))
    return summary, statistics(samples) if samples else None


def batch(pool, cases, mode, bank):
    jobs = [(seed,idx,mode,fault,bank.weights()) for seed,idx,fault in cases]
    rows,stats = zip(*pool.map(trial,jobs))
    print(mode,len(rows),[(r["seed"],r["reason"]) for r in rows if not r["success"]],flush=True)
    return rows,stats


def curriculum(history,seed):
    """Prioritize under-sampled, difficult target/fault combinations, training only."""
    import math
    scores = {}
    for i in range(4):
        for fault in (None,"shift","late_shift"):
            group = [r for r in history if r["selection"]==i and r["fault"]==fault]
            loss = sum((not r["success"])+min(1,r["forecast"].get("rmse_mm",[5])[-1]/6)
                       for r in group)
            scores[i,fault] = loss/(1+len(group))+math.sqrt(2*math.log(2+len(history))/(1+len(group)))
    return seed,*max(scores,key=scores.get)


def metrics(rows):
    errors = [r["forecast"]["rmse_mm"] for r in rows if r["forecast"]]
    return dict(n=len(rows),verified=sum(r["success"] for r in rows),
                false_success=sum(r["success"] and not r["settled"] for r in rows),
                steps=sum(r["steps"] for r in rows)/len(rows),
                final_mm=sum(r["actual_mm"] for r in rows)/len(rows),
                mean_rmse_mm=[round(sum(x)/len(x),5) for x in zip(*errors)])


def decision(ref, candidate):
    keys = lambda rows:[(r["seed"],r["selection"],r["fault"]) for r in rows]
    if not ref or keys(ref)!=keys(candidate) or len(set(keys(ref)))!=len(ref):
        raise ValueError("Unpaired evaluation")
    if any(not b["success"] or not b["settled"] for b in candidate):
        return "reject"
    a,b = metrics(ref),metrics(candidate)
    if (not a["mean_rmse_mm"] or not b["mean_rmse_mm"] or b["steps"]>a["steps"]*1.05
            or b["final_mm"]>a["final_mm"]+.5 or b["mean_rmse_mm"][-1]>a["mean_rmse_mm"][-1]*1.02):
        return "retain"
    return "eligible"


def run(out,start,count,size,workers,previous=None):
    if not (2<=count<=4096 and 2<=size<=500 and 1<=workers<=8 and 0<=start<=1000000-count-size):
        raise ValueError("Invalid round")
    if previous:
        ledger = json.loads((previous/"ledger.json").read_text())
        base = TransitionBank.load(previous/"bank.json")
        if sorted(base.seeds)!=ledger["trained"] or base.n!=ledger["transitions"]:
            raise ValueError("Mismatched checkpoint")
    else:
        base = TransitionBank.load(ROOT/"benchmarks/results/phase8/bank.json")
        ledger = dict(history=[],held=[],anchor=[],round=0)
    if (base.seeds | set(ledger["held"])) & set(range(start,start+count+size)):
        raise ValueError("Reused training or evaluation seed")
    out.mkdir(parents=True,exist_ok=False)
    import copy
    bank = copy.deepcopy(base)
    history = ledger["history"]
    with ProcessPoolExecutor(workers) as pool:
        for offset in range(0,count,6):
            # Reserve each slot once within this wave, even before feedback arrives.
            pending = history[:]
            cases = []
            for seed in range(start+offset,start+min(offset+6,count)):
                case = curriculum(pending,seed)
                cases.append(case)
                pending.append(dict(selection=case[1],fault=case[2],success=True,forecast={}))
            rows,stats = batch(pool,cases,"mpc",bank)
            for r,stat in zip(rows,stats):
                if stat is None:
                    raise ValueError("No usable transitions")
                history.append(r)
                bank.add(r["seed"],stat)
        bank.save(out/"bank.json")
        fresh = [(start+count+i,i%4,[None,"shift","late_shift"][i%3]) for i in range(size)]
        report = {}
        for name,cases in [("fresh",fresh),("retention",ledger["anchor"])]:
            if not cases:
                continue
            split = report[name] = {}
            for arm,mode,model in [("single","jepa",base),("prior","mpc",base),("candidate","mpc",bank)]:
                if name=="retention" and arm=="single":
                    continue
                rows,_ = batch(pool,cases,mode,model)
                split[arm] = dict(metrics=metrics(rows),rows=rows)
            split["decision"] = decision(split["prior"]["rows"],split["candidate"]["rows"])
        ledger.update(round=ledger["round"]+1,trained=sorted(bank.seeds),transitions=bank.n,
                      anchor=ledger["anchor"] or fresh,held=ledger["held"]+[x[0] for x in fresh])
        report["eligible"] = all(split["decision"]=="eligible" for split in report.values())
        for name,data in [("report",report),("ledger",ledger)]:
            (out/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--previous",type=Path)
    p.add_argument("--start",type=int,default=210000)
    p.add_argument("--count",type=int,default=12)
    p.add_argument("--size",type=int,default=8)
    p.add_argument("--workers",type=int,default=6)
    run(**vars(p.parse_args()))
