"""Train on paired MuJoCo outcomes, then evaluate frozen retrieval on disjoint scenes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.contact_lab import run
from rua.grasp_memory import GraspMemory, LOW, HIGH


def evaluate(memory, seeds, reverse=False):
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or set(memory.rows).intersection(seeds):
        raise ValueError("Need independent evaluation scenes")
    results = []
    examples = {}
    for seed in seeds:
        cases = {}
        for name, policy in (("low", lambda _: LOW), ("high", lambda _: HIGH), ("reuse", memory)):
            r = run(seed, policy, reverse=reverse, recover=name == "reuse")
            if "force_n" not in r:
                raise RuntimeError((seed, r["reason"]))
            if name == "reuse":
                r["evidence"] = memory.recommend(r["observation"]["size_m"][1])
            if name == "reuse" and r["success"] and not cases["low"]["success"] and not examples:
                examples = dict(before=baseline, after=r)
            if name == "low":
                baseline = r
            cases[name] = {k:v for k,v in r.items() if k != "trace"}
        results.append(cases)
    metrics = {}
    for name in ("low", "high", "reuse"):
        rows = [c[name] for c in results]
        metrics[name] = dict(first_try=sum(r["success"] and not r["retries"] for r in rows),
                             placed=sum(r["success"] for r in rows), count=len(rows),
                             attempts=sum(1+r["retries"] for r in rows),
                             mean_force_n=round(float(np.mean([f for r in rows
                                for f in [r["force_n"],r.get("retry_force_n")] if f is not None])), 3),
                             reasons=dict(Counter(r["reason"] for r in rows)))
    return dict(metrics=metrics, cases=results, example=examples,
                max_xy_mm=max(c["low"]["xy_error_mm"] for c in results),
                max_yaw_deg=max(c["low"]["yaw_error_deg"] for c in results))


def preview_data(report):
    splits = ("heldout", "reversed_mass")
    preview = {k:report[k]["metrics"] for k in splits}
    preview["examples"] = {k:report[k]["example"] for k in splits}
    return preview


def main(out, bank=None):
    out.mkdir(parents=True, exist_ok=False)
    if bank:
        memory = GraspMemory(json.loads(bank.read_text()))
    else:
        memory = GraspMemory()
        for seed in range(16):
            memory.learn(run(seed, lambda _: LOW), run(seed, lambda _: HIGH))
    (out/"pairs.json").write_text(json.dumps(list(memory.rows.values()), indent=2))
    print("Paired training scenes", len(memory.rows), flush=True)
    report = dict(engine=mujoco.__version__, motion_authorized=False, training_count=len(memory.rows))
    for split, seeds in (("heldout", range(100, 124)), ("reversed_mass", range(200, 208)),
                         ("confirmation", range(400, 416))):
        res = evaluate(memory, seeds, reverse=split != "heldout")
        report[split] = res
        print(split, res["metrics"], res["max_xy_mm"], res["max_yaw_deg"], flush=True)
    report["negative"] = [run(300, memory, hide=True), run(301, memory, delay_ms=160)]
    (out/"report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
    preview = preview_data(report)
    (out/"contact-example.json").write_text(json.dumps(preview, allow_nan=False))
    if [r["reason"] for r in report["negative"]] != ["missing", "stale"]:
        raise RuntimeError("Failed observation checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bank", type=Path)
    args = parser.parse_args()
    main(args.output, args.bank)
