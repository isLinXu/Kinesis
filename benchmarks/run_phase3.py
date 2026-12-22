"""Paired fixed-command and closed-loop disturbance experiments in fresh simulators."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.config import RUAConfig
from rua.counterfactual import compare
from rua.episode import replay
from rua.runtime import RUARuntime


def baseline(name, hz=25):
    rt = RUARuntime(RUAConfig())
    args = dict(obj_id="blue_cube")
    if name == "push_object":
        args.update(direction="right", distance_m=.12)
    elif name == "pick_and_place":
        args["zone_id"] = "tray_a"
    if not rt.agent.execute_skill_program([dict(name=name, args=args)])["ok"]:
        raise RuntimeError("Task compilation failed")
    for _ in range(hz*20):
        rt.step_once(1/hz)
        if not rt.agent.is_busy():
            break
    for _ in range(12):
        rt.step_once(1/hz)
    data = json.loads(json.dumps(rt.episode.export(), allow_nan=False))
    if replay(data)["metrics"]["stable"] != 1:
        raise RuntimeError(f"Baseline failed: {name} at {hz} Hz")
    return data


def cases():
    for hz in (10, 25, 60):
        data = baseline("push_object", hz)
        for phase in ("push_descend", "push_sweep"):
            ticks = [e["tick"] for e in data["events"] if e.get("phase") == phase]
            yield data, hz, phase, ticks[len(ticks)//2], .16, .04, "PASS"
        if hz == 25:
            yield data, hz, "small_shift", 48, -.06, .09, "PASS"
            yield data, hz, "unreachable", 35, .4, -.22, "PUSH_GOAL_OUT_OF_REACH"
            yield data, hz, "blocked", 35, -.23, .09, "PUSH_APPROACH_BLOCKED"
    for name in ("pick_object", "pick_and_place"):
        data = baseline(name)
        held = [e["tick"] for e in data["events"] if e["kind"] == "step" and e["state"]["held"]]
        yield data, 25, name+"_before_grasp", 15, .16, .04, "PASS"
        yield data, 25, name+"_slip", held[len(held)//2], .16, .04, "PASS"


def evaluate():
    rows = []
    for data, hz, label, tick, x, y, expected in cases():
        move = dict(tick=tick, obj_id="blue_cube", x=x, y=y)
        b = compare(data, move)["closed_loop"]
        out = b["outcome"]
        passed = (b["stable"] if expected == "PASS"
                  else not b["stable"] and out["status"] == "FAIL" and out["detail"] == expected)
        passed = passed and max(b["other_displacement_mm"].values(), default=0.) == 0.
        row = dict(case=label, hz=hz, disturbance=move, expected=expected, passed=passed,
                   original_end=b["original_end"], fixed_stable=b["fixed_stable"], stable=b["stable"],
                   outcome=out, other_displacement_mm=b["other_displacement_mm"],
                   recovery=[(e["tick"], e["detail"]) for e in b["recoveries"]])
        print(label, hz, passed, out["tick"], out["detail"], row["recovery"], flush=True)
        rows.append(row)
    return dict(checks=len(rows), passed=sum(r["passed"] for r in rows),
                fixed_stable=sum(r["fixed_stable"] for r in rows),
                closed_stable=sum(r["stable"] for r in rows), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    result = evaluate()
    if args.save:
        with args.save.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    if result["passed"] != result["checks"]:
        raise SystemExit("Unexpected recovery or failure")
