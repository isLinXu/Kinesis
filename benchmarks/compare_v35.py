"""Combine 40 tasks by instruction. The two experiments have different starts."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"


def compare():
    with (ROOT / "v35_paired/paired.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["condition"] == "standard"]
    pairs = {(r["task"], r["start"]): r for r in rows}
    with (ROOT / "v35/tasks.csv").open() as f:
        full = list(csv.DictReader(f))
    tasks = {r["task"] for r in full}
    if (len(tasks) != 40 or len(full) != 40 or len(rows) != 80 or
            set(pairs) != {(t, i) for t in tasks for i in ("38", "47")}):
        raise ValueError("Unexpected task or start coverage")
    table = []
    for r in full:
        a, b = (pairs[r["task"], i] for i in ("38", "47"))
        if (a["instruction"] != b["instruction"] or a["instruction"] != r["instruction"]
                or a["bank"] != b["bank"] or
                str(a["bank"] != "held_out") != r["known"]):
            raise ValueError(f"Instruction mismatch {r['task']}")
        row = dict(task=r["task"], instruction=r["instruction"], bank=a["bank"])
        for arm, name in (("v34", "v34"), ("v35", "placement")):
            for metric in ("success", "stable"):
                row[name+"_"+metric] = sum(int(x[arm+"_"+metric]) for x in (a,b))
        outcomes = [r["full_37"], r["full_46"]]
        if not set(outcomes) <= {"stable", "transient", "failed"}:
            raise ValueError("Unknown OpenServo outcome")
        row["open_success"] = 2 - outcomes.count("failed")
        row["open_stable"] = outcomes.count("stable")
        table.append(row)
    with (ROOT / "v35/comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for bank in ("native", "extended", "held_out", "all"):
        group = [r for r in table if bank == "all" or r["bank"] == bank]
        print(bank, {k:sum(r[k] for r in group) for k in list(table[0])[3:]})
    return table


if __name__ == "__main__":
    compare()
