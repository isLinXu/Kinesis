"""Deterministic tabletop push matrix and negative controls. No hardware or LLM."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rua.episode import metrics, replay
from rua.runtime import RUARuntime


def run(rt, oid, hz, distance, blocked, output):
    rt.reset_all()
    if not blocked:
        rt.desktop_robot.pos = [.35, -.22, 0.]
    obj = rt.env.objects[oid]
    x, y = obj.pos[:2]
    response = rt.agent.execute_skill_program([{
        "name": "push_object", "args": {"obj_id": oid, "direction": "right", "distance_m": distance}
    }])
    if not response["ok"]:
        raise RuntimeError(response["reply"])
    for _ in range(10 * hz):
        rt.step_once(1 / hz)
        if not rt.agent.is_busy():
            break
    else:
        raise TimeoutError((oid, hz, distance))
    for _ in range(10):
        rt.step_once(1 / hz)
    raw = json.dumps(rt.episode.export(), allow_nan=False)
    key = f"{oid}_{hz}hz_{round(distance*100)}cm" + ("_blocked" if blocked else "")
    if output:
        with (output / f"{key}.json").open("x") as f:
            f.write(raw)
    report = replay(json.loads(raw))
    result, = report["results"]
    dx, dy = obj.pos[0]-x, obj.pos[1]-y
    if blocked:
        passed = result["detail"] == "PUSH_APPROACH_BLOCKED" and dx == dy == 0
    else:
        passed = (result["status"] == "PASS" and report["metrics"]["stable"] == 1
                  and abs(dx-distance) <= .02 and abs(dy) <= .015)
    return dict(case=key, expected_block=blocked, passed=passed, dx_m=round(dx, 5),
                dy_m=round(dy, 5), ticks=report["ticks"], result=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for recordings and summary")
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    rt = RUARuntime()
    rt.cfg.jepa.shadow_mode = True
    rows = [run(rt, oid, hz, distance, False, args.output)
            for hz in (10, 25, 60) for oid in ("blue_cube", "red_mug")
            for distance in (.06, .12, .18)]
    rows.append(run(rt, "red_mug", 25, .12, True, args.output))
    summary = dict(checks=len(rows), passed=sum(row["passed"] for row in rows),
                   clear_path=metrics([row["result"] for row in rows if not row["expected_block"]]),
                   all_cases=metrics([row["result"] for row in rows]))
    print(json.dumps(summary, indent=2))
    if args.output:
        (args.output / "summary.json").write_text(json.dumps(dict(**summary, cases=rows), indent=2))
    if summary["passed"] != len(rows):
        raise SystemExit([r["case"] for r in rows if not r["passed"]])


if __name__ == "__main__":
    main()
