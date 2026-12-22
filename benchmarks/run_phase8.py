"""Train, freeze, evaluate and confirm paired perception-to-action trials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.transition_bank import TransitionBank, statistics
from rua.visual_pick import run_scene


def trial(args):
    seed,arm,w,fault = args
    r,samples = run_scene(seed,seed%2,mode={"servo":"servo","train":"collect"}.get(arm,"jepa"),
                          weights=w,fault=fault)
    summary = {k:v for k,v in r.items() if k not in ("views","stages","motion_authorized","mode")}
    summary["arm"] = arm
    return summary, statistics(samples) if arm=="train" else None


def aggregate(rows):
    def mean(field):
        return round(sum(r[field] for r in rows)/len(rows),4)
    return dict(count=len(rows),verified=sum(r["success"] for r in rows),
                false_successes=sum(r["success"] and not r["settled"] for r in rows),
                steps=mean("steps"),final_mm=mean("actual_mm"),raw_mm=mean("raw_mm"),
                prediction_mm=mean("predicted_mm"),changed=mean("changed"),compensated=mean("compensated"),fallback=mean("fallback"))


def gate(rows):
    ref = [r for r in rows if r["arm"]=="frozen"]
    new = [r for r in rows if r["arm"]=="calibrated"]
    if not ref or [r["seed"] for r in ref]!=[r["seed"] for r in new] or len({r["seed"] for r in ref})!=len(ref):
        raise ValueError("Expected unique paired scenes")
    if any((b["success"] and not b["settled"]) or (a["success"] and not b["success"])
           for a,b in zip(ref,new)):
        return "reject"
    a,b = aggregate(ref),aggregate(new)
    if (b["steps"]<=1.05*a["steps"] and b["final_mm"]<=a["final_mm"]+.5
            and b["prediction_mm"] < .95*b["raw_mm"] and b["verified"]==b["count"]):
        return "candidate"
    return "retain"


def run(out,workers,base=None,start=0,count=64,size=24,evaluation_start=30000):
    if not (1<=workers<=8 and 0<=count<=4096 and (count>=2 or base is not None) and 0<=evaluation_start<=989000 and 2<=size<=1000 and 0<=start<=1000000-count):
        raise ValueError("Invalid experiment size")
    bank = TransitionBank.load(base) if base else TransitionBank()
    train = range(start,start+count)
    splits = {"validation":range(evaluation_start,evaluation_start+size),"confirmation":range(evaluation_start+10000,evaluation_start+10000+size)}
    held = set().union(*splits.values())
    if bank.seeds.intersection(train) or (bank.seeds | set(train)) & held:
        raise ValueError("Overlapping experiment seeds")
    out.mkdir(parents=True,exist_ok=False)
    record = dict(schema=1,training=[],motion_authorized=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(i,"train",None,"shift" if i%4==0 else None) for i in train]
        for row,stats in pool.map(trial,jobs):
            bank.add(row["seed"],stats)
            record["training"].append(row)
        bank.save(out/"bank.json")
        bank = TransitionBank.load(out/"bank.json")
        record["transitions"] = bank.n
        print("Frozen",len(bank.seeds),bank.n,flush=True)
        arms = {"servo":None,"frozen":None,"calibrated":bank.weights()}
        for split,seeds in splits.items():
            jobs = [(i,a,w,{0:"shift",3:"late_shift"}.get(i%4)) for i in seeds for a,w in arms.items()]
            rows = [r for r,_ in pool.map(trial,jobs)]
            metrics = {a:aggregate([r for r in rows if r["arm"]==a]) for a in arms}
            record[split] = dict(metrics=metrics,decision=gate(rows),rows=rows)
            print(split,metrics,gate(rows),flush=True)
    decisions = [record[k]["decision"] for k in splits]
    record["decision"] = "candidate" if set(decisions)=={"candidate"} else (
        "reject" if "reject" in decisions else "retain")
    (out/"report.json").write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--base",type=Path)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--count",type=int,default=64)
    parser.add_argument("--size",type=int,default=24)
    parser.add_argument("--evaluation-start",type=int,default=30000)
    args=parser.parse_args()
    for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
        os.environ[key]="1"
    run(args.out,args.workers,args.base,args.start,args.count,args.size,args.evaluation_start)
