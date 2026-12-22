"""Build a standalone Inspector example and check its baseline and altered tabletop replay."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.episode import replay
from rua.runtime import RUARuntime


def example():
    rt = RUARuntime()
    rt.cfg.jepa.shadow_mode = True
    for obj_id in ("blue_cube", "red_mug"):
        result = rt.agent.execute_skill_program([dict(name="push_object", args=dict(
            obj_id=obj_id, distance_m=.12, direction="right"))])
        if not result["ok"]:
            raise RuntimeError(result["reply"])
        for _ in range(200):
            rt.step_once()
            if not rt.agent.is_busy():
                break
        for _ in range(12):
            rt.step_once()
    return rt.episode.export()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", type=Path, help="write a new example JSON")
    args = parser.parse_args()
    data = example()
    report = replay(data, perturbation=dict(tick=35, obj_id="blue_cube", x=.16, y=.04))
    if ([r["status"] for r in report["results"]] != ["PASS", "FAIL"]
            or report["metrics"]["stable"] != 1 or report["branch"]["metrics"]["stable"] != 0):
        raise SystemExit("Unexpected baseline or perturbation outcome")
    if args.save:
        with args.save.open("x") as out:
            json.dump(data, out, allow_nan=False, separators=(",", ":"))
    print(json.dumps(dict(baseline=report["metrics"], altered=report["branch"]["metrics"]), indent=2))
