"""Reject incomplete or unpaired v3.8 records before reading aggregate outcomes."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v38 import manifest,horizon,path_for
from jepa_lab.protocol_v38 import OUT,BLIND,ARMS,SUITES,HOLDOUT,DATA
from jepa_lab.protocol_v33 import digest


def validate(suite,rows):
    index = {(r["task"],r["init"],r["arm"]):r for r in rows}
    expected = {(f"{suite}:{i}",start,arm) for i in range(10) for start in BLIND
                for arm in (ARMS if start==BLIND[0] else ("full",))}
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
        if (t is not None and (arm not in ("slip","slip_no_guard") or not 10<=t<r["steps"])
                or r["forced"]!=(min(8,r["steps"]-t) if t is not None else 0)):
            raise ValueError("Unmatched disturbance")
        c = r["counts"]
        disabled = {"no_mpc":("mpc_calls","macro_calls","mpc_change"),"no_guard":("veto",),
                    "slip_no_guard":("veto",),"no_verifier":("verified","failed_checks"),
                    "no_budget":("budget_checks",),"no_skill":("skill_steps",)}
        if any(c[k] for k in disabled.get(arm,())):
            raise ValueError("Ablation mismatch")
        if arm=="no_skill" and r["specialized"]:
            raise ValueError("Unexpected skill use")
        if any(not 0<=p<=1 or type(y)!=bool or not (0<=a<6 and 0<=b<6) for p,y,a,b in r["scores"]):
            raise ValueError("Invalid verification sample")
        if any(not 0<=left<=horizon(suite)-10 for _,_,left,_,_ in r["decisions"]):
            raise ValueError("Stage budget mismatch")
        if any(not 0<=score<=1 or type(outcome)!=bool for score,outcome in r["probes"]):
            raise ValueError("Invalid release event")
        if any(remaining!=horizon(suite)-10-step for step,_,_,remaining,_ in r["events"]):
            raise ValueError("Invalid remaining budget")
    return index


def average(values):
    values = list(values)
    return float(np.mean(values)) if values else None


def score(pairs):
    return dict(n=len(pairs),positive=sum(int(y) for p,y in pairs),
                brier=average((p-y)**2 for p,y in pairs),
                positive_score=average(p for p,y in pairs if y),
                negative_score=average(p for p,y in pairs if not y))


def metrics(rows):
    def weighted(key,num):
        n = sum(r[num] for r in rows)
        if n:
            return (sum(np.array(r[key])*r[num] for r in rows if r[num])/n).tolist()
    checks = [(p,y) for r in rows for _,y,p in r["checks"] if None not in (p,y)]
    cm = [[sum(int(y)==i and int(p>=.55)==j for p,y in checks) for j in (0,1)] for i in (0,1)]
    forced = [r for r in rows if r["forced"]]
    keys = set().union(*(r["counts"] for r in rows))
    scores = [x for row in rows for x in row["scores"]]
    confusion = np.zeros((6,6),dtype=int)
    for _,_,pred,gt in scores:
        confusion[gt,pred] += 1
    contact = [r for r in forced if r["was_gripped"]]
    return dict(class_counts=confusion.tolist(),frames=score([(p,y) for p,y,_,_ in scores]),
                specialized=sum(r["specialized"] for r in rows),touching=len(contact),
                recovered=sum(r["stable"] for r in contact),
                n=len(rows),success=sum(r["success"] for r in rows),stable=sum(r["stable"] for r in rows),
                steps=sum(r["steps"] for r in rows),retries=sum(r["retries"] for r in rows),
                moving=sum(r["moving"] for r in rows),pose=weighted("error","moving"),
                unfiltered=weighted("raw","moving"),release=score([e for r in rows for e in r["probes"]]),
                physical=sum(r["physical"] for r in rows),contact_mse=weighted("contact_mse","physical"),
                decisions=score(checks),confusion=cm,triggered=len(forced),
                success_after_trigger=sum(r["success"] for r in forced),
                stable_after_trigger=sum(r["stable"] for r in forced),
                counts={k:sum(r["counts"].get(k,0) for r in rows) for k in sorted(keys)},
                final_predicates=sum(bool(y) for r in rows for y in r["final"]),
                predicate_count=sum(y is not None for r in rows for y in r["final"]))


def compare(rows,ref,key):
    diff = [int(r[key])-int(ref[r["task"]][key]) for r in rows]
    up,down = diff.count(1),diff.count(-1)
    return dict(gained=up,lost=down,p=binomtest(up,up+down).pvalue if up+down else 1.)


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
    paired = {}
    for arm in ARMS:
        rows = [index[t,BLIND[0],arm] for t in tasks]
        name = "slip" if arm=="slip_no_guard" else "full"
        ref = {t:index[t,BLIND[0],name] for t in tasks}
        paired[arm] = dict(metrics(rows),versus=name,
            long=metrics([r for r in rows if r["task"].startswith("libero_10:")]),
            differences={k:compare(rows,ref,k) for k in ("success","stable")})
    matched = [t for t in tasks if index[t,BLIND[0],"slip"]["trigger"] is not None
               and index[t,BLIND[0],"slip"]["trigger"]==index[t,BLIND[0],"slip_no_guard"]["trigger"]]
    sensitivity = dict(same_trigger={a:metrics([index[t,BLIND[0],a] for t in matched])
                                     for a in ("slip","slip_no_guard")},
                       same_contact={a:metrics([index[t,BLIND[0],a] for t in matched if all(
                           index[t,BLIND[0],k]["was_gripped"] for k in ("slip","slip_no_guard"))])
                           for a in ("slip","slip_no_guard")})
    result = dict(sensitivity=sensitivity,files=hashes,lock=digest(lock),runtime=versions.pop(),episodes=len(index),
                  steps=sum(r["steps"] for r in index.values()),post=sum(len(r["post"]) for r in index.values()),
                  full=metrics(full),paired=paired,known=metrics([r for r in full if r["known"]]),
                  heldout=metrics([r for r in full if not r["known"]]),
                  suites={s:metrics([r for r in full if r["task"].startswith(s+":")]) for s in SUITES})
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (OUT/"tasks.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        arms = [(BLIND[0],a) for a in ARMS]+[(BLIND[1],"full")]
        writer.writerow(["task","instruction","known"]+[f"{a}_{i}" for i,a in arms])
        def outcome(r):
            return "stable" if r["stable"] else "transient" if r["success"] else "failed"
        for t in tasks:
            r = index[t,BLIND[0],"full"]
            writer.writerow([t,r["instruction"],r["known"]]+[outcome(index[t,i,a]) for i,a in arms])
    print("Validated",len(index),"episodes across",len(tasks),"tasks")


if __name__=="__main__":
    main()
