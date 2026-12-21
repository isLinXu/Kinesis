"""Unblind all arms together, only after validating the locked paired protocol."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from statistics import mean, median

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_v34 import manifest
from jepa_lab.protocol_v33 import digest
from jepa_lab.protocol_v34 import ARMS,BLIND,OUT


def validate(reports,plan,lock):
    expected = {(t,i) for t in plan["tasks"] for i in plan["blind"]}
    if set(reports)!=set(plan["arms"]) or len({(r["device"],r["mujoco"]) for r in reports.values()})!=1:
        raise ValueError("Missing arms or inconsistent simulator")
    tables = {}
    states = {}
    for arm,report in reports.items():
        if report["arm"]!=arm or report["lock"]!=lock:
            raise ValueError("Incompatible experiment")
        rows = report["episodes"]
        table = {(r["task"],r["init"]):r for r in rows}
        if set(table)!=expected or len(table)!=len(rows):
            raise ValueError("Incomplete or duplicated episodes")
        for key,row in table.items():
            task,init = key
            suite = task.split(":")[0]
            budget = plan["budgets"][suite]
            ok = row["success"]
            if (row["seed"]!=34000+init or ok is not (row["stage"]=="success")
                    or row["stable"] is not (ok and all(row["post"]))
                    or len(row["post"])!=(plan["post_steps"] if ok else 0)
                    or not 1<=row["steps"]<=budget or (not ok and row["steps"]!=budget)
                    or sum(row["phases"].values())!=row["steps"]
                    or len(row["localization"])!=(2 if suite=="libero_10" else 1)
                    or len(row["targets"])!=len(row["localization"])
                    or (arm=="no_retry" and row["attempts"])
                    or (arm=="no_visual_gate" and row["gates"])
                    or any(not math.isfinite(v) or v<0 for obj in row["localization"] for v in obj.values())):
                raise ValueError(f"Invalid episode {key} in {arm}")
            pair = (row["state"],row["instruction"],row["seed"])
            if states.setdefault(key,pair)!=pair:
                raise ValueError("Unpaired starting conditions")
        tables[arm] = table
    if len({(k[0],v[0]) for k,v in states.items()})!=len(expected):
        raise ValueError("Duplicate test starts")
    return tables


def stats(rows):
    attempts = [a for r in rows for a in r["attempts"]]
    loc = [x for r in rows for x in r["localization"]]
    return dict(n=len(rows),success=sum(r["success"] for r in rows),
                stable=sum(r["stable"] for r in rows),steps=sum(r["steps"] for r in rows),
                post_steps=sum(len(r["post"]) for r in rows),
                prior_budget_success=sum(r["success"] and r["steps"]<=(220 if r["task"].startswith("libero_10:") else 185)
                                         for r in rows),
                stages=dict(Counter(r["stage"] for r in rows)),
                attempts=len(attempts),recontacts=sum(a["contact"] for a in attempts),
                bilateral=sum(a["bilateral"] for a in attempts),
                retry_episodes=sum(bool(r["attempts"]) for r in rows),
                successes_with_retry=sum(r["success"] and bool(r["attempts"]) for r in rows),
                gates=dict(sum((Counter(r["gates"]) for r in rows),Counter())),
                localization_n=len(loc),
                localization={k:dict(mean=mean(x[k] for x in loc),median=median(x[k] for x in loc),
                                     worst=max(x[k] for x in loc)) for k in loc[0]})


def main():
    path = OUT/"manifest.json"
    plan = json.loads(path.read_text())
    if plan!=manifest():
        raise ValueError("Changed source, weight or protocol")
    reports = {a:json.loads((OUT/f"{a}.json").read_text()) for a in ARMS}
    tables = validate(reports,plan,digest(path))
    summary = dict(lock=digest(path),arms={},paired={})
    for a,t in tables.items():
        rows = list(t.values())
        arm = stats(rows)
        arm["by_task"] = {s:dict(success=sum(t[s,i]["success"] for i in BLIND),
                                 stable=sum(t[s,i]["stable"] for i in BLIND)) for s in plan["tasks"]}
        arm["by_start"] = {i:sum(r["success"] for r in rows if r["init"]==i) for i in BLIND}
        summary["arms"][a] = arm
        if a!="full":
            summary["paired"][a+"_to_full"] = {
                k:dict(Counter(f'{int(r[k])}->{int(tables["full"][key][k])}' for key,r in t.items()))
                for k in ("success","stable")}
    with (OUT/"paired.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        fields = ("success","stable","steps","phase","retries","drawer_mm")
        writer.writerow(["task","init"]+[f"{a}_{f}" for a in ARMS for f in fields])
        for key in tables["full"]:
            cells = list(key)
            for a in ARMS:
                r = tables[a][key]
                travel = next((round(t["travel_m"]*1000,2) for t in r["targets"] if t["drawer"]),"")
                cells.extend([int(r["success"]),int(r["stable"]),r["steps"],r["stage"],len(r["attempts"]),travel])
            writer.writerow(cells)
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    for a,row in summary["arms"].items():
        print(a,row["n"],row["success"],row["stable"])


if __name__=="__main__":
    main()
