"""Reject incomplete or unpaired v3.9 records before reading aggregate outcomes."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v39 import manifest,horizon,path_for
from jepa_lab.protocol_v39 import OUT,BLIND,ARMS,SUITES,HOLDOUT,DATA,CORE,arms,WEIGHTS
from benchmarks.summarize_v38 import metrics
import torch
from jepa_lab.protocol_v33 import digest


def validate(suite,rows):
    index = {(r["task"],r["init"],r["arm"]):r for r in rows}
    expected = {(f"{suite}:{i}",start,arm) for i in range(10) for start in BLIND
                for arm in arms(start)}
    if len(rows)!=len(index) or index.keys()!=expected:
        raise ValueError("Missing, unexpected or duplicate episode")
    starts = {(t,e["stream"]):e for t in range(10)
              for e in json.loads(path_for(suite,t).read_text())["episodes"]}
    for (task,start,arm),r in index.items():
        entry = starts[int(task.split(":")[1]),start]
        ref = index[task,start,"full"]
        other = index[task,BLIND[int(start==BLIND[0])],"full"]
        if (r["seed"]!=entry["seed"] or r["state"]!=entry["sha"] or r["known"]!=(int(task.split(":")[1]) not in HOLDOUT[suite])
                or any(r[k]!=ref[k] for k in ("state","rgb","settled","seed"))
                or r["instruction"]!=other["instruction"] or r["state"]==other["state"]
                or r["settled"]==other["settled"]):
            raise ValueError("Unpaired episodes")
        if (not 10<r["steps"]<=horizon(suite) or type(r["success"])!=bool
                or len(r["post"])!=10*r["success"] or any(type(v)!=bool for v in r["post"])
                or r["stable"]!=(r["success"] and all(r["post"]))):
            raise ValueError("Invalid outcome")
        t = r["trigger"]
        if (t is not None and (not arm.startswith("slip") or not 10<=t<r["steps"])
                or r["forced"]!=(min(8,r["steps"]-t) if t is not None else 0)):
            raise ValueError("Unmatched disturbance")
        c = r["counts"]
        if arm.endswith("no_mpc") and any(c[k] for k in ("mpc_calls","macro_calls","mpc_change","macro_rejected")):
            raise ValueError("MPC active in ablation")
        if arm.endswith("no_recovery") and any(c[k] for k in ("scans","consensus","stage_return","second_pass")):
            raise ValueError("Recovery active in ablation")
        if (arm=="no_axis" and c["axis"] or arm=="ungated" and (c["rejected"] or c["macro_rejected"])
                or c["proposed"]!=c["rejected"]+c["mpc_change"]
                or not 0<=c["proposed"]<=c["mpc_calls"] or c["mpc_calls"]!=len(r["uncertainty"])
                or any(not np.isfinite(v) or v<0 for v in r["uncertainty"])
                or any(not np.isfinite(v) or v<0 for pair in r["calibration"] for v in pair)):
            raise ValueError("Invalid intervention accounting")
        if any(not 0<=p<=1 or type(y)!=bool or not (0<=a<6 and 0<=b<6) for p,y,a,b in r["scores"]):
            raise ValueError("Invalid verification sample")
        if any(not 0<=left<=horizon(suite)-10 for _,_,left,_,_ in r["decisions"]):
            raise ValueError("Stage budget mismatch")
        if any(not 0<=score<=1 or type(outcome)!=bool for score,outcome in r["probes"]):
            raise ValueError("Invalid release event")
        if any(remaining!=horizon(suite)-10-step for step,_,_,remaining,_ in r["events"]):
            raise ValueError("Invalid remaining budget")
    for i in range(10):
        if any(len({index[f"{suite}:{i}",b,"full"][k] for b in BLIND})!=len(BLIND)
               for k in ("state","settled","seed")):
            raise ValueError("Repeated start")
    return index


def paired(pairs,key):
    # Resample tasks, retaining all layouts of each sampled task.
    clusters = {}
    for left,right in pairs:
        if (left["task"],left["init"])!=(right["task"],right["init"]):
            raise ValueError("Misaligned comparison")
        clusters.setdefault(left["task"],[]).append(int(left[key])-int(right[key]))
    changes = [x for task in clusters.values() for x in task]
    up,down = changes.count(1),changes.count(-1)
    if not changes:
        return dict(n=0)
    means = [np.mean(v) for v in clusters.values()]
    draws = np.random.default_rng(390).choice(means,(20000,len(means))).mean(1)
    return dict(n=len(changes),gained=up,lost=down,delta=float(np.mean(changes)),
                ci95=np.quantile(draws,[.025,.975]).tolist(),
                p=binomtest(up,up+down).pvalue if up+down else 1.)


def contrast(index,keys,left,right):
    pairs = [(index[t,b,left],index[t,b,right]) for t,b in keys]
    return dict(left=left,right=right,**{a:metrics([index[t,b,a] for t,b in keys]) for a in (left,right)},
                differences={k:paired(pairs,k) for k in ("success","stable")})


def calibration(rows,threshold):
    probes = [p for r in rows for p in r["calibration"]]
    result = dict(threshold_mm=threshold)
    for key,high in (("low",False),("high",True)):
        errors = [e for s,e in probes if (s>threshold)==high]
        result[key] = dict(n=len(errors),error_mm=float(np.mean(errors)) if errors else None)
    return result


def main():
    lock = OUT/"manifest.json"
    if json.loads(lock.read_text())!=manifest():
        raise ValueError("Seal mismatch")
    hashes,index,versions = {},{},set()
    train = {ep["sha"] for f in DATA.glob("libero_*.json") for ep in json.loads(f.read_text())["episodes"]}
    for s in SUITES:
        path = OUT/f"{s}.json"
        report = json.loads(path.read_text())
        if report["suite"]!=s or report["lock"]!=digest(lock):
            raise ValueError("Incompatible result")
        index.update(validate(s,report["episodes"]))
        versions.add((report["device"],report["mujoco"]))
        hashes[s] = digest(path)
    if len(versions)!=1 or len({r["instruction"] for r in index.values()})!=40:
        raise ValueError("Mixed runtimes or repeated instruction")
    if any(r["state"] in train for r in index.values()):
        raise ValueError("Training start leak")
    tasks = sorted({t for t,_,_ in index})
    full = [r for r in index.values() if r["arm"]=="full"]
    keys = [(t,b) for t in tasks for b in BLIND]
    first = [(t,BLIND[0]) for t in tasks]
    extra = {}
    for a in ARMS[2:]:
        ref = "slip" if a.startswith("slip_") else "delay" if a=="delay_no_mpc" else "full"
        extra[a] = contrast(index,first,ref,a)
    matched = {}
    for a in ("slip_no_mpc","slip_no_recovery"):
        same = [(t,b) for t,b in first if index[t,b,"slip"]["trigger"] is not None
                and index[t,b,"slip"]["trigger"]==index[t,b,a]["trigger"]
                and all(index[t,b,k]["was_gripped"] for k in ("slip",a))]
        matched[a] = contrast(index,same,"slip",a)
    stats = torch.load(WEIGHTS,weights_only=True,map_location="cpu")["stats"]
    groups = {s:[k for k in keys if k[0].startswith(s+":")] for s in SUITES}
    for term in ("drawer","stove","microwave"):
        groups[term] = [(t,b) for t,b in keys if term in index[t,b,"full"]["instruction"]]
    for name,known in (("known",True),("heldout",False)):
        groups[name] = [(t,b) for t,b in keys if index[t,b,"full"]["known"]==known]
    result = dict(files=hashes,lock=digest(lock),runtime=versions.pop(),episodes=len(index),
                  steps=sum(r["steps"] for r in index.values()),post=sum(len(r["post"]) for r in index.values()),
                  reset_retries=sum(r["reset_retries"] for r in index.values()),
                  primary=contrast(index,keys,*CORE),extra=extra,matched=matched,
                  groups={k:contrast(index,v,*CORE) for k,v in groups.items()},
                  training=stats,calibration=calibration(full,stats["ensemble"]["threshold"]))
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (OUT/"tasks.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        fields = [(b,a) for b in BLIND for a in arms(b)]
        writer.writerow(["task","instruction","known"]+[f"{a}_{i}" for i,a in fields])
        def outcome(r):
            return "stable" if r["stable"] else "transient" if r["success"] else "failed"
        for t in tasks:
            r = index[t,BLIND[0],"full"]
            writer.writerow([t,r["instruction"],r["known"]]+[outcome(index[t,i,a]) for i,a in fields])
    print("Validated",len(index),"episodes across",len(tasks),"tasks")


if __name__=="__main__":
    main()
