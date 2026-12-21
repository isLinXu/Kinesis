"""Check all 16 matched trials and summarize paired, per-init and diagnostic results."""
import json
import math
from collections import Counter
from pathlib import Path

if __package__:
    from .summarize_contrast import TASKS
else:
    from summarize_contrast import TASKS


def validate(rows):
    pairs = {(t, i): {} for t in TASKS for i in (3, 9)}
    for r in rows:
        t, i, arm = r["task"], r["init"], r["mpc"]
        limit = 220 if t.startswith("libero_10:") else 185
        pair = pairs.get((t, i))
        if pair is None or type(arm) is not bool or arm in pair or r["seed"] != 100+(i==9):
            raise ValueError("Invalid pairing")
        if (not 1 <= r["steps"] <= limit or r["plans"] != (r["steps"]+3)//4
                or r["full_chunks"] != r["steps"]//4
                or not 0 <= r["changes"] <= (r["plans"] if arm else 0)
                or r["termination"] not in ("success","env_done","step_limit")
                or r["success"] is not (r["termination"] == "success")
                or r["success"] is not (r["stage"] == "success")
                or (r["termination"] == "step_limit" and r["steps"] != limit)
                or not r["targets"]):
            raise ValueError("Invalid episode")
        if r["full_chunks"] and not all(math.isfinite(v) and v >= 0 for v in r["mean_errors_mm"]):
            raise ValueError("Invalid error")
        pair[arm] = r
    for pair in pairs.values():
        if len(pair)!=2 or pair[True]["instruction"]!=pair[False]["instruction"]:
            raise ValueError("Missing or mismatched pair")
    return pairs


def stats(rows):
    goals = [t for r in rows for t in r["targets"] if not t["drawer"]]
    chunks = sum(r["full_chunks"] for r in rows)
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                steps=sum(r["steps"] for r in rows), plans=sum(r["plans"] for r in rows),
                changes=sum(r["changes"] for r in rows), stages=dict(Counter(r["stage"] for r in rows)),
                targets=len(goals), contacts=sum(t["contact_steps"]>0 for t in goals),
                bilateral=sum(t["grasp_steps"]>0 for t in goals), lifts=sum(t["lift_m"]>.04 for t in goals),
                full_chunks=chunks, mean_errors_mm=[
                    sum(r["mean_errors_mm"][i]*r["full_chunks"] for r in rows if r["full_chunks"])/chunks
                    for i in range(2)] if chunks else None)


def summarize(rows):
    pairs = validate(rows)
    result = {}
    for arm, label in [(False,"actor"),(True,"mpc")]:
        subset = [p[arm] for p in pairs.values()]
        result[label] = dict(all=stats(subset), by_init={i:stats([r for r in subset if r["init"]==i])
                                                         for i in (3,9)})
    result["paired"] = dict(Counter(f'{int(p[False]["success"])}->{int(p[True]["success"])}'
                                    for p in pairs.values()))
    return result


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent/"results"
    data = json.loads((folder/"v31_mujoco.json").read_text())
    report = dict(checkpoint=data["checkpoint"], **summarize(data["episodes"]))
    (folder/"v31_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for key in ("actor","mpc"):
        print(key,report[key]["all"])
    print(report["paired"])
