"""Refuse incomplete or mismatched paired experiments before reporting outcomes."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jepa_lab.protocol_v32 import ARMS, TEST, COLLECT, ROOT, CKPT, MODEL
from benchmarks.summarize_contrast import TASKS

OUT = ROOT/"benchmarks/results/v32"


def validate(reports, collected, arms=ARMS):
    seen = {(r["task"],r["state"]) for r in collected}
    expected = {(t,i) for t in TASKS for i in TEST}
    if set(TEST).intersection(COLLECT) or min(TEST)<=15:
        raise ValueError("Train-test overlap")
    if len({(r["device"],r["base"],r["mujoco"]) for r in reports.values()})!=1:
        raise ValueError("Inconsistent environment")
    if len({reports[a]["model"] for a in arms if a!="v31"})!=1:
        raise ValueError("Inconsistent adapter weights")
    tables = {}
    for arm in arms:
        report = reports[arm]
        rows = report["episodes"]
        table = {(r["task"],r["init"]):r for r in rows}
        if arm!=report["arm"] or set(table)!=expected or len(table)!=len(rows):
            raise ValueError("Missing, duplicate or mislabeled episodes")
        for (task,i),r in table.items():
            limit = 220 if task.startswith("libero_10:") else 185
            if (r["seed"]!=4100+i or not 1<=r["steps"]<=limit
                    or r["termination"] not in ("success","env_done","step_limit")
                    or (r["termination"]=="step_limit" and r["steps"]!=limit)
                    or r["success"] is not (r["termination"]=="success")
                    or r["success"] is not (r["stage"]=="success")
                    or r["plans"]!=(r["steps"]+3)//4
                    or sum(r["choices"].values())!=r["plans"]
                    or sum(r["reasons"].values())!=r["plans"]
                    or r["reasons"].get("intervene",0)!=r["plans"]-r["choices"].get("policy",0)
                    or (arm in ("actor","v31","direct") and r["choices"]!={"policy":r["plans"]})
                    or (task,r["state"]) in seen
                    or (arm!="v31" and not math.isfinite(r["mean_uncertainty"]))):
                raise ValueError(f"Invalid record {task} {i} {arm}")
            if arm!=arms[0]:
                ref = tables[arms[0]][task,i]
                if any(ref[k]!=r[k] for k in ("state","instruction","seed")):
                    raise ValueError("Unpaired observations")
        if len({(r["task"],r["state"]) for r in rows})!=len(rows):
            raise ValueError("Repeated state")
        tables[arm] = table
    return tables


def stats(rows):
    def counts(field):
        return dict(sum((Counter(r[field]) for r in rows), Counter()))
    targets = [t for r in rows for t in r["targets"] if not t["drawer"]]
    retries = [r for r in rows if r["recovery"]]
    return dict(n=len(rows),successes=sum(r["success"] for r in rows),
                steps=sum(r["steps"] for r in rows),plans=sum(r["plans"] for r in rows),
                stages=dict(Counter(r["stage"] for r in rows)), choices=counts("choices"),
                reasons=counts("reasons"), recovery_chunks=sum(r["recovery"] for r in rows),
                recovery_episodes=len(retries), successes_with_recovery=sum(r["success"] for r in retries),
                placement_chunks=sum(r["place"] for r in rows), targets=len(targets),
                contact=sum(t["contact_steps"]>0 for t in targets),
                bilateral=sum(t["grasp_steps"]>0 for t in targets),
                raised=sum(t["lift_m"]>.04 for t in targets),
                by_init={i:sum(r["success"] for r in rows if r["init"]==i) for i in TEST})


def main():
    reports = {a:json.loads((OUT/f"{a}.json").read_text()) for a in ARMS}
    training = json.loads((OUT.parent/"v32_training.json").read_text())
    base, model = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (CKPT, MODEL)]
    if reports["v31"]["base"]!=base or reports["actor"]["model"]!=model or training["base"]!=base:
        raise ValueError("Unexpected checkpoint")
    tables = validate(reports,training["episodes"])
    result = dict(base=base, model=model, arms={}, paired={})
    for a,table in tables.items():
        result["arms"][a] = stats(list(table.values()))
    for a,b in [("v31","actor"),("actor","mpc"),("actor","gated"),("mpc","gated")]:
        result["paired"][a+"_"+b] = dict(Counter(
            str(int(r["success"]))+"->"+str(int(tables[b][k]["success"])) for k,r in tables[a].items()))
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (OUT/"paired.csv").open("w",newline="",encoding="utf-8") as file:
        writer = csv.writer(file)
        fields = ("stage","steps","interventions","recovery_chunks","drawer_mm")
        writer.writerow(["task","init"]+[f"{a}_{f}" for a in ARMS for f in fields])
        for key in tables["v31"]:
            cells = list(key)
            for a in ARMS:
                r = tables[a][key]
                drawer = next((round(t["travel_m"]*1000,2) for t in r["targets"] if t["drawer"]), "")
                cells.extend([r["stage"],r["steps"],r["reasons"].get("intervene",0),r["recovery"],drawer])
            writer.writerow(cells)
    print(result["paired"])


if __name__=="__main__":
    main()
