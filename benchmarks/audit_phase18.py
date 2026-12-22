"""Check all rollout denominators and produce versioned, disjoint scorecards."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase18 import grid, fresh, transfer, summary
from rua.multitask import TASKS


def read_group(path,cases):
    expected = [(seed,idx,TASKS[t],fault) for seed,idx,t,fault in cases]
    report = json.loads((path/"report.json").read_text())
    rows = report["rows"]
    traces = [json.loads(line) for line in (path/"traces.jsonl").read_text().splitlines()]
    if ([(r["seed"],r["object"],r["task"],r["fault"]) for r in rows]!=expected
            or len(traces)!=len(rows) or report["metrics"]!=summary(rows)):
        raise ValueError("invalid denominator or metrics")
    for row,record in zip(rows,traces):
        steps = record.pop("trajectory",[])
        if row!=record or len(steps)!=row["steps"]:
            raise ValueError("missing trajectory")
        if row["success"] and (not row["review"] or not row["settled"] or not row["lifted"]
                               or row["clearance"]<.045 or row["reason"]!="verified"):
            raise ValueError("unsupported success")
        if row["fault"]=="blind" and (row["success"] or row["reason"]!="vision_lost" or len(steps)!=8):
            raise ValueError("vision loss regression")
    return rows


def report(root):
    base = read_group(root/"heldout",grid())
    active = read_group(root/"active",grid())
    red = read_group(root/"fresh",fresh())
    final = read_group(root/"transfer",transfer())
    windows = read_group(root/"return",[c for c in [*grid(),*fresh()] if c[2]==4 and c[3]=="obstacle"])
    windows += read_group(root/"transfer_window",[c for c in transfer() if c[2]==4 and c[3]=="obstacle"])
    # The timed return branch is reachable only for inspection with an obstacle.
    timed = {r["seed"]:r for r in windows}
    combined = [timed.get(r["seed"],r) for r in active+red+final]
    if len({r["seed"] for r in combined})!=len(combined):
        raise ValueError("duplicate scenes")
    failures = [r for r in combined if r["fault"]!="blind" and not r["success"]]
    return dict(baseline=summary(base),side_camera=summary(active),
                timed_reruns=windows,red_transfer=summary(red),new_scenes=summary(combined[-10:]),
                integrated=summary(combined),failures=failures,
                min_clearance=min(r["clearance"] for r in combined if r["fault"]=="obstacle" and r["success"]))


if __name__=="__main__":
    result = report(Path(sys.argv[1]))
    print(result["integrated"],result["failures"])
    with open(sys.argv[2],"x") as out:
        json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
