"""Pair by scene, target and disturbance before comparing completed trajectories."""
from pathlib import Path
import argparse
import json
import math
from statistics import mean


def summarize(rows):
    groups = {mode:{} for mode in ("mpc","risk_mono","risk")}
    for row in rows:
        group = groups[row["mode"]]
        key = row["seed"],row["selection"],row["fault"]
        if key in group:
            raise ValueError("Duplicate case")
        group[key] = row
    if not rows or any(g.keys()!=groups["mpc"].keys() for g in groups.values()):
        raise ValueError("Incomplete comparison")
    common = [k for k in groups["mpc"] if all(g[k]["success"] and g[k]["settled"] for g in groups.values())]
    result = dict(shared_completions=len(common))
    for mode,g in groups.items():
        summary = result[mode] = dict(count=len(g),verified=sum(r["success"] for r in g.values()),
            false_successes=sum(r["success"] and not r["settled"] for r in g.values()),
            stopped=[k for k in g if not g[k]["success"]])
        summary["totals"] = {k:sum(r[k] for r in g.values()) for k in ("side_views","side_recoveries","risk_changes")}
        if common:
            summary["shared_means"] = {k:mean(g[i][k] for i in common)
                                       for k in ("steps","actual_mm","peak_held_acceleration")}
        for label in ("all","held"):
            records = [r[label] for r in g.values() if label in r]
            n = sum(r["n"] for r in records)
            if n:
                summary[label] = dict(n=n,coverage=sum(r["n"]*r["coverage"] for r in records)/n,
                    rmse_mm=math.sqrt(sum(r["n"]*r["rmse_mm"]**2 for r in records)/n))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    report = summarize(json.loads(args.pairs.read_text()))
    with args.output.open("x") as out:
        json.dump(report,out,indent=2,allow_nan=False)
