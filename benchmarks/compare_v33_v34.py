"""Compare counts by task across two different LIBERO protocols, without pairing starts.

Run after summarize_v34.py. Uses only published JSON, no local robot models.
The old-budget column truncates the observed v3.4 rollout at v3.3's deadline.
"""
import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def read(version, arm, tasks, starts):
    report = json.loads((RESULTS / version / f"{arm}.json").read_text())
    rows = report["episodes"]
    keys = {(r["task"], r["init"]) for r in rows}
    if len(keys) != len(rows) or keys != {(t, i) for t in tasks for i in starts}:
        raise ValueError(f"Unexpected coverage for {version}/{arm}")
    return {task: [r for r in rows if r["task"] == task] for task in tasks}


def main():
    folder = RESULTS / "v34"
    plan = json.loads((folder / "manifest.json").read_text())
    tasks = plan["tasks"]
    fixed = read("v33", "fixed", tasks, (21, 31, 41))
    adaptive = read("v33", "adaptive", tasks, (21, 31, 41))
    full = read("v34", "full", tasks, plan["blind"])
    summary = json.loads((folder / "summary.json").read_text())["arms"]["full"]

    def wins(rows):
        return sum(r["success"] for r in rows)

    rows = []
    for task in tasks:
        limit = 220 if task.startswith("libero_10:") else 185
        episodes = full[task]
        early = wins(r for r in episodes if r["steps"] <= limit)
        stable = sum(r["stable"] for r in episodes)
        if summary["by_task"][task] != dict(success=wins(episodes), stable=stable):
            raise ValueError(f"Inconsistent v3.4 summary for {task}")
        rows.append([task, wins(fixed[task]), wins(adaptive[task]), early, wins(episodes), stable])
    if sum(row[3] for row in rows) != summary["prior_budget_success"]:
        raise ValueError("Inconsistent prior budget count")
    with (folder / "comparison.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["task", "v33_fixed", "v33_adaptive", "v34_full_by_v33_deadline",
                         "v34_full", "v34_full_stable"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
