"""Validate the paired LIBERO protocol before aggregating complete runs."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results"
TASKS = ["libero_spatial:0", "libero_spatial:1", "libero_object:0", "libero_object:1",
         "libero_goal:0", "libero_goal:2", "libero_10:0", "libero_10:1"]


def validate(tag, data):
    expected = {(task, init) for task in (TASKS[::2] if tag == "v2" else TASKS) for init in (3, 9)}
    rows = data["episodes"]
    by_key = {(r["task"], r["init"]): r for r in rows}
    if set(by_key) != expected or len(by_key) != len(rows):
        raise ValueError(f"Incomplete or duplicated episodes for {tag}")
    if (data["image_size"], data["execute"], data["domain_id"]) != (128, 4, None if tag == "v2" else 4):
        raise ValueError(f"Protocol mismatch for {tag}")
    for (task, init), r in by_key.items():
        limit = 220 if task.startswith("libero_10:") else 185
        if (r["seed"] != 100 + (init == 9) or not 1 <= r["steps"] <= limit
                or not math.isfinite(r["max_eef_disp_m"])
                or r["termination"] not in {"success", "step_limit", "env_done"}
                or r["success"] is not (r["termination"] == "success")
                or (r["termination"] == "step_limit" and r["steps"] != limit)):
            raise ValueError(f"Invalid result {tag} {task} {init}")
    return by_key


def stats(rows):
    return dict(n=len(rows), successes=sum(r["success"] for r in rows),
                steps=sum(r["steps"] for r in rows),
                mean_peak_eef_m=round(mean(r["max_eef_disp_m"] for r in rows), 5),
                termination=dict(Counter(r["termination"] for r in rows)))


def main():
    directory = ROOT / "contrast_mujoco"
    runs = {k: json.loads((directory / f"{k}.json").read_text()) for k in ("v2", "before", "after")}
    if len({(v["device"], v["mujoco"]) for v in runs.values()}) != 1:
        raise ValueError("Different simulators or devices")
    if len({v["weights"] for v in runs.values()}) != 3:
        raise ValueError("Duplicate model")
    tables = {k: validate(k, v) for k, v in runs.items()}
    report = {}
    for tag, table in tables.items():
        for key, row in table.items():
            for field in ("instruction", "in_local_train"):
                if row[field] != tables["before"][key][field]:
                    raise ValueError(f"Unmatched {field} for {key}")
        rows = list(table.values())
        report[tag] = dict(all=stats(rows), paired_v2=stats([table[key] for key in tables["v2"]]),
                           by_init={i: stats([r for r in rows if r["init"] == i]) for i in (3, 9)})
    report["paired_before_after"] = dict(Counter(
        f'{int(row["success"])}->{int(tables["after"][key]["success"])}'
        for key, row in tables["before"].items()))
    out = json.dumps(report, indent=2, allow_nan=False)
    (directory / "summary.json").write_text(out+"\n")
    print(out)


if __name__ == "__main__":
    main()
