"""Validate ablation integrity and report paired outcomes and object-motion errors."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.summarize_v32 import validate, stats
from jepa_lab.protocol_v33 import ROOT, CKPT, ARMS, TEST, checkpoint, digest

OUT = ROOT/"benchmarks/results/v33"


def summarize(rows,arm):
    for r in rows:
        if (sum(r["phases"].values())!=r["plans"]
                or r["reasons"].get("recover",0)!=r["recovery"]
                or (arm=="no_recovery" and (r["recovery"] or r["retries"]))
                or len(r["retries"])>2
                or r["windows"]!=(r["steps"]//4 if len(r["targets"])==1 else 0)
                or not 0<=r["moving"]<=r["windows"]):
            raise ValueError("Invalid diagnostics")
    result = stats(rows)
    events = [e for r in rows for e in r["retries"]]
    result.update(attempts=len(events), retry_contacts=sum(e["contact"] for e in events),
                  retry_grasps=sum(e["grasp"] for e in events),
                  phases=dict(sum((Counter(r["phases"]) for r in rows),Counter())))
    for n,k in (("windows","errors_mm"),("moving","moving_mm")):
        total = sum(r[n] for r in rows)
        result[n] = total
        result[k] = [sum(r[n]*r[k][j] for r in rows if r[n])/total
                     for j in range(2)] if total else None
    return result


def main():
    training = json.loads((OUT.parent/"v33_round2.json").read_text())
    reports = {a:json.loads((OUT/f"{a}.json").read_text()) for a in ARMS}
    if (training["base"]!=digest(CKPT) or reports["adaptive"]["base"]!=training["base"]
            or reports["adaptive"]["model"]!=digest(checkpoint(2))
            or any(r["init"] in TEST for r in training["episodes"])):
        raise ValueError("Training mismatch")
    tables = validate(reports,training["episodes"],ARMS)
    result = dict(base=training["base"],model=digest(checkpoint(2)),arms={},paired={})
    for arm,table in tables.items():
        result["arms"][arm] = summarize(list(table.values()),arm)
    for a in ARMS[:-1]:
        result["paired"][a+"_to_adaptive"] = dict(Counter(
            f'{int(r["success"])}->{int(tables["adaptive"][k]["success"])}'
            for k,r in tables[a].items()))
    with (OUT/"paired.csv").open("w",newline="") as file:
        writer = csv.writer(file)
        fields = ("stage","steps","interventions","retries","retry_grasps","drawer_mm")
        writer.writerow(["task","init"]+[f"{a}_{k}" for a in ARMS for k in fields])
        for key in tables["adaptive"]:
            cells = list(key)
            for arm in ARMS:
                r = tables[arm][key]
                drawer = next((round(t["travel_m"]*1000,2) for t in r["targets"] if t["drawer"]),"")
                cells.extend([r["stage"],r["steps"],r["reasons"].get("intervene",0),
                              len(r["retries"]),sum(e["grasp"] for e in r["retries"]),drawer])
            writer.writerow(cells)
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["paired"])


if __name__=="__main__":
    main()
