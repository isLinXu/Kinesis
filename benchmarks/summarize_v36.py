"""Validate complete, sealed v3.6 records before emitting paired estimates."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v36 import manifest, horizon, blackout
from jepa_lab.protocol_v36 import OUT, BLIND, ARMS, SUITES, HOLDOUT, RELEASE, DATA
from jepa_lab.protocol_v33 import digest


def validate(suite,rows):
    expected = {(f"{suite}:{t}",i,a) for t in range(10) for i in BLIND
                for a in (ARMS if i==BLIND[0] else ("full",))}
    index = {(r["task"],r["init"],r["arm"]):r for r in rows}
    if len(index)!=len(rows) or set(index)!=expected:
        raise ValueError("Incomplete, unexpected or duplicate record")
    for (task,i,arm),row in index.items():
        ref = index[task,i,"full"]
        other = index[task,BLIND[1] if i==BLIND[0] else BLIND[0],"full"]
        if (row["seed"]!=36000+i or row["known"]!=(int(task.split(":")[1]) not in HOLDOUT[suite])
                or row["instruction"]!=other["instruction"]
                or any(row[k]!=ref[k] for k in ("state","seed","rgb","settled"))
                or row["state"]==other["state"] or row["settled"]==other["settled"]):
            raise ValueError("Unpaired state or prompt")
        if (not 10<row["steps"]<=horizon(suite) or type(row["success"])!=bool
                or len(row["post"])!=10*row["success"] or any(type(x)!=bool for x in row["post"])
                or row["stable"]!=(row["success"] and all(row["post"]))
                or row["masked"]!=sum(blackout(t,arm) for t in range(row["steps"]-10))):
            raise ValueError("Invalid budget, perturbation or outcome")
        c = row["counts"]
        if ((arm=="no_space" and c["spatial"]) or
                (arm=="no_risk" and (c["risk_hold"] or row["terminal"] is not None or row["probes"])) or
                (arm=="no_recovery" and (c["stage_retry"] or c["revisit"])) or
                (arm in ("no_memory","occluded_no_memory") and (c["associations"] or c["recovered"]))):
            raise ValueError("Ablation violation")
        if any(not 0<=p<=1 or type(y)!=bool for p,y in row["probes"]):
            raise ValueError("Invalid forecast")
    return index


def mean(items):
    items = list(items)
    return float(np.mean(items)) if items else None


def scoring(probes):
    return dict(n=len(probes),stable=sum(int(y) for _,y in probes),
                brier=mean((p-y)**2 for p,y in probes),
                training_prior=mean((111/142-y)**2 for p,y in probes),
                positive_mean=mean(p for p,y in probes if y),
                negative_mean=mean(p for p,y in probes if not y))


def metrics(rows):
    n = sum(r["moving"] for r in rows)
    counts = set().union(*(r["counts"] for r in rows))
    return dict(n=len(rows),success=sum(r["success"] for r in rows),
                stable=sum(r["stable"] for r in rows),steps=sum(r["steps"] for r in rows),
                initial=np.mean([e for r in rows for e in r["initial"]],0).tolist(),
                destination=mean(e for r in rows for e in r["destination"]),
                moving=n,motion=(sum(np.array(r["error"])*r["moving"] for r in rows if r["moving"])/n
                                  ).tolist() if n else None,
                identity=mean(r["identity"] for r in rows if r["identity"] is not None),
                reappearance=mean(r["reappearance"] for r in rows if r["reappearance"] is not None),
                visible_n=sum(r["reappearance"] is not None for r in rows),
                retries=sum(r["retries"] for r in rows),
                releases=scoring([e for r in rows for e in r["probes"]]),
                forced=scoring([(r["terminal"],all(r["post"][5:])) for r in rows
                                if r["terminal"] is not None]),
                counts={k:sum(r["counts"].get(k,0) for r in rows) for k in sorted(counts)})


def contrast(rows,ref,field):
    delta = [int(r[field])-int(ref[r["task"]][field]) for r in rows]
    plus,minus = delta.count(1),delta.count(-1)
    return dict(gains=plus,losses=minus,
                exact_p=binomtest(plus,plus+minus).pvalue if plus+minus else 1.)


def main():
    lock = OUT/"manifest.json"
    if manifest()!=json.loads(lock.read_text()):
        raise ValueError("Changed seal")
    index,hashes = {},{}
    versions = set()
    for suite in SUITES:
        path = OUT/f"{suite}.json"
        data = json.loads(path.read_text())
        hashes[suite] = digest(path)
        if data["suite"]!=suite or data["lock"]!=digest(lock):
            raise ValueError("Invalid suite or seal")
        versions.add((data["device"],data["mujoco"]))
        index.update(validate(suite,data["episodes"]))
    if len(versions)!=1 or len({r["instruction"] for r in index.values()})!=40:
        raise ValueError("Mixed runtimes or repeated instructions")
    full = [r for r in index.values() if r["arm"]=="full"]
    for s,ids in RELEASE.items():
        for t in ids:
            starts = {r["state"] for r in json.loads((DATA/f"release_{s}_{t}.json").read_text())}
            if any(index[f"{s}:{t}",i,"full"]["state"] in starts for i in BLIND):
                raise ValueError("Release state leak")
    tasks = sorted({r["task"] for r in full})
    paired = {}
    for a in ARMS:
        rows = [index[t,BLIND[0],a] for t in tasks]
        base = "occlusion" if a=="occluded_no_memory" else "full"
        ref = {t:index[t,BLIND[0],base] for t in tasks}
        paired[a] = dict(metrics(rows),vs=base,heldout=metrics([r for r in rows if not r["known"]]),
                         differences={k:contrast(rows,ref,k) for k in ("success","stable")})
    report = dict(lock=digest(lock),runtime=versions.pop(),files=hashes,episodes=len(index),
                  steps=sum(r["steps"] for r in index.values()),post=sum(len(r["post"]) for r in index.values()),
                  full=metrics(full),paired=paired,known=metrics([r for r in full if r["known"]]),
                  heldout=metrics([r for r in full if not r["known"]]),
                  suites={s:metrics([r for r in full if r["task"].startswith(s+":")]) for s in SUITES})
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (OUT/"tasks.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        arms = [(BLIND[0],a) for a in ARMS]+[(BLIND[1],"full")]
        writer.writerow(["task","instruction","known"]+[f"{a}_{i}" for i,a in arms])
        def outcome(r):
            return "stable" if r["stable"] else "transient" if r["success"] else "failed"
        for task in tasks:
            row = index[task,BLIND[0],"full"]
            writer.writerow([task,row["instruction"],row["known"]]+[outcome(index[task,i,a]) for i,a in arms])
    print("Validated",len(index),"episodes across",len(tasks),"tasks")


if __name__=="__main__":
    main()
