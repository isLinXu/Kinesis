"""Validate the complete v3.5 lock and paired records before reporting any scores."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v35 import manifest, horizon
from benchmarks import edge_v35
from jepa_lab.protocol_v33 import digest
from jepa_lab.protocol_v35 import SUITES, BLIND, ARMS, HOLDOUT, OUT


def validate(suite, rows):
    expected = {(f"{suite}:{tid}",i,a) for tid in range(10)
                for i in BLIND for a in (ARMS if i==BLIND[0] else ("full",))}
    index = {(r["task"],r["init"],r["arm"]):r for r in rows}
    if len(index)!=len(rows) or index.keys()!=expected:
        raise ValueError("Missing, duplicate or unexpected episode")
    for (task,i,a),r in index.items():
        base = index[task,i,"full"]
        other = index[task,BLIND[1] if i==BLIND[0] else BLIND[0],"full"]
        if (r["state"]!=base["state"] or r["state"]==other["state"] or
            r["instruction"]!=other["instruction"] or r["seed"]!=35000+i or
            r["known"]!=(int(task.split(":")[1]) not in HOLDOUT[suite])):
            raise ValueError("Unpaired start or instruction")
        if (type(r["success"])!=bool or any(type(x)!=bool for x in r["post"]) or
            len(r["post"])!=10*r["success"] or r["stable"]!=(r["success"] and all(r["post"])) or
            not 10<r["steps"]<=horizon(suite)):
            raise ValueError("Invalid success or budget")
        checks = int(a!="no_verify" and r["success"])
        if ((r["forecast"] is not None)!=checks or len(r["inspections"])!=2*checks or
            (a=="no_verify" and (r["counts"]["checks"] or r["counts"]["waits"])) or
            (a=="no_track" and (r["flow_updates"] or r["counts"]["reanchors"])) or
            (a=="no_open" and r["counts"]["detections"])):
            raise ValueError("Inconsistent ablation")
    return index


def average(xs):
    return float(np.mean(xs)) if xs else None


def metrics(rows):
    scores = [r for r in rows if r["forecast"] is not None]
    valid = [r for r in rows if r["slots"]==r["goals"]]
    def weighted(key,n):
        count = sum(r[n] for r in valid)
        if count:
            return (sum(r[n]*np.array(r[key]) for r in valid if r[n])/count).tolist()
    def risk(key):
        return average([(key(r)-r["stable"])**2 for r in scores])
    counts = {k:sum(r["counts"][k] for r in rows) for k in rows[0]["counts"]}
    return dict(n=len(rows),success=sum(r["success"] for r in rows),stable=sum(r["stable"] for r in rows),
                counts=counts,retries=sum(r["retries"] for r in rows),
                interventions=sum(r["gates"].get("intervene",0) for r in rows),
                unmatched_episodes=len(rows)-len(valid),
                initial=np.mean([e for r in valid for e in r["initial"]],0).tolist() if valid else None,
                all_pose=weighted("error","windows"),moving_pose=weighted("moving_error","moving"),
                moving_windows=sum(r["moving"] for r in valid),
                multi_episodes=sum(r["identity"] is not None for r in valid),
                nearest_slot=average([r["identity"] for r in valid if r["identity"] is not None]),
                forecasts=len(scores),forecast_mse=risk(lambda r:r["forecast"]),
                constant_one_mse=risk(lambda r:1.),step5_mse=risk(lambda r:r["inspections"][0]),
                stable_score=average([r["forecast"] for r in scores if r["stable"]]),
                unstable_score=average([r["forecast"] for r in scores if not r["stable"]]))


def paired(rows,reference):
    result = metrics(rows)
    for field in ("success","stable"):
        delta = [int(r[field])-int(reference[r["task"]][field]) for r in rows]
        gain,loss = delta.count(1),delta.count(-1)
        result[field+"_vs_full"] = dict(gains=gain,losses=loss,
            p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.)
    return result


def main():
    lock = OUT/"manifest.json"
    if json.loads(lock.read_text())!=manifest():
        raise ValueError("Protocol or checkpoint changed")
    edge_v35.verify()
    index = {}
    versions = set()
    hashes = {}
    for suite in SUITES:
        path = OUT/f"{suite}.json"
        data = json.loads(path.read_text())
        if data["suite"]!=suite or data["lock"]!=digest(lock):
            raise ValueError("Mismatched lock or suite")
        versions.add((data["device"],data["mujoco"]))
        hashes[suite] = digest(path)
        index.update(validate(suite,data["episodes"]))
    if len(versions)!=1:
        raise ValueError("Mixed runtimes")
    full = [r for r in index.values() if r["arm"]=="full"]
    ref = {r["task"]:r for r in full if r["init"]==BLIND[0]}
    if len({r["instruction"] for r in full})!=40:
        raise ValueError("Repeated tasks")
    report = dict(hashes=hashes,amendment=digest(edge_v35.lock),lock=digest(lock),runtime=versions.pop(),full=metrics(full),
                  original39=metrics([r for r in full if r["task"]!="libero_10:9"]),
                  amended=metrics([r for r in full if r["task"]=="libero_10:9"]),
                  steps=sum(r["steps"] for r in index.values()),
                  probe_steps=sum(len(r["post"]) for r in index.values()),
                  known=metrics([r for r in full if r["known"]]),
                  heldout=metrics([r for r in full if not r["known"]]),
                  suites={s:metrics([r for r in full if r["task"].startswith(s+":")]) for s in SUITES},
                  paired={a:paired([index[t,BLIND[0],a] for t in ref],ref) for a in ARMS})
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (OUT/"tasks.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        arms = [(i,a) for i in BLIND for a in (ARMS if i==BLIND[0] else ("full",))]
        writer.writerow(["task","instruction","known"]+[f"{a}_{i}" for i,a in arms])
        for task,r in sorted(ref.items()):
            def outcome(row):
                return "stable" if row["stable"] else "transient" if row["success"] else "failed"
            writer.writerow([task,r["instruction"],r["known"]]+[outcome(index[task,i,a]) for i,a in arms])
    print("Validated",len(index),"episodes across",len(ref),"tasks")


if __name__=="__main__":
    main()
