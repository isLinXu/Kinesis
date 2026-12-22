"""Post-validation diagnostics, with one row per paired start and no policy feedback."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "v40"


def status(row):
    if not row["success"]:
        return "failed"
    if row["stable"]:
        return "stable"
    return "lost_hold" if not all(row["post"][:5]) else "lost_retreat"


def gates(row):
    for check, truth in zip(row["preconditions"], row["required_truth"], strict=True):
        decision = "passed" if check[-1] else "blocked"
        yield decision + "_" + {True: "true", False: "false", None: "unknown"}[truth]


def audit(rows):
    statuses = Counter(status(r) for r in rows)
    windows = Counter(str(r["post"].index(False) + 1) for r in rows
                      if r["success"] and not r["stable"])
    events = Counter(k for r in rows for k in gates(r))
    interventions = Counter(k for r in rows for k, v in r["counts"].items() if v)
    return dict(status=statuses, first_loss_step=windows, preconditions=events,
                episodes_with_event=interventions,
                successes_after_retry=sum(r["stable"] and r["retries"] > 0 for r in rows),
                episodes_with_retry=sum(r["retries"] > 0 for r in rows))


def task_randomization(tasks, field):
    """Exact two-sided sensitivity test, flipping paired labels by whole task."""
    differences = [v["v40_"+field]-v["v39_"+field] for v in tasks.values()]
    distribution = Counter({0: 1})
    for delta in differences:
        updated = Counter()
        for value, weight in distribution.items():
            updated[value+delta] += weight
            updated[value-delta] += weight
        distribution = updated
    extreme = sum(n for v, n in distribution.items() if abs(v) >= abs(sum(differences)))
    return dict(nonzero_tasks=sum(x != 0 for x in differences), p=extreme / 2**len(differences))


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    manifest = (OUT / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != summary["lock"]:
        raise ValueError("Manifest changed")
    rows = []
    for suite, digest in summary["files"].items():
        raw = (OUT / f"{suite}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Revalidate changed suite")
        rows.extend(json.loads(raw)["episodes"])
    idx = {(r["task"], r["init"], r["arm"]): r for r in rows}
    keys = sorted((t, b) for t, b, a in idx if a == "full")
    if len(keys) != 240 or len(idx) != len(rows) or len(rows) != 960:
        raise ValueError("Incomplete experiment")
    pairs = []
    changes = Counter()
    per_task = {}
    for t, b in keys:
        new, old = (idx[t,b,a] for a in ("full", "v39"))
        changes[status(old) + " -> " + status(new)] += 1
        stats = per_task.setdefault(t, Counter())
        pair = dict(task=t, stream=b, seed=new["seed"], instruction=new["instruction"])
        for name, row in (("v40", new), ("v39", old)):
            pair[name] = status(row)
            pair[name+"_steps"] = row["steps"]
            pair[name+"_retries"] = row["retries"]
            pair[name+"_final"] = "".join("?" if v is None else str(int(v)) for v in row["final"])
            for field in ("success", "stable"):
                stats[name+"_"+field] += row[field]
        pair["preconditions"] = " ".join(gates(new))
        for field in ("success", "stable"):
            delta = int(new[field]) - int(old[field])
            pair[field+"_delta"] = delta
            stats[field+"_wins"] += delta > 0
            stats[field+"_losses"] += delta < 0
        pairs.append(pair)
    with (OUT / "paired_diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    arms = {a: audit([r for r in rows if r["arm"] == a]) for a in sorted({r["arm"] for r in rows})}
    result = dict(lock=summary["lock"], transitions=changes, tasks=per_task, arms=arms)
    result["task_randomization"] = {k: task_randomization(per_task, k) for k in ("success","stable")}
    (OUT / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
