"""Check the separate missed-grasp intervention against the unperturbed starts."""
import json
from benchmarks.summarize_paired_v36 import load, OUT, ROOT, digest


def main():
    clean = load()
    folder = OUT/"miss"
    lock = folder/"manifest.json"
    plan = json.loads(lock.read_text())
    if plan!=dict(parent=digest(OUT/"manifest.json"),candidate=digest(OUT/"candidate.json"),
                  driver=digest(ROOT/"benchmarks/recovery_v36.py"),
                  code=digest(ROOT/"jepa_lab/recovery_v36.py"),
                  starts=[35,36],tasks=[0,1,7],arms=["learned","fusion","repair"],forced=16):
        raise ValueError("Intervention protocol mismatch")
    rows = []
    for tid in plan["tasks"]:
        for i in plan["starts"]:
            task = f"libero_10:{tid}"
            ref = clean[task,i]["learned"]
            for arm in plan["arms"]:
                r = json.loads((folder/f"basket_{tid}_{i}_{arm}.json").read_text())
                if (r["lock"]!=digest(lock) or r["arm"]!=arm or
                        any(r[k]!=ref[k] for k in ("task","instruction","init","seed","state","rgb",
                                                   "settled","device","mujoco"))):
                    raise ValueError("Mismatched episode")
                lift = next(t for t,j,p,_ in r["trace"] if j==0 and p=="lift")
                if (r["events"]!=dict(forced=16,lift=lift-9,finished=True) or not 10<r["steps"]<=460
                        or len(r["post"])!=10*r["success"] or r["stable"]!=(r["success"] and all(r["post"]))):
                    raise ValueError(f"Invalid intervention {task} {i} {arm}")
                reclose = sum(t>lift and j==0 and p=="close" for t,j,p,_ in r["trace"])
                rows.append(dict(task=task,start=i,arm=arm,reclose=reclose,
                                 **{k:r[k] for k in ("success","stable","steps","retries")}))
    for a in plan["arms"]:
        rs = [r for r in rows if r["arm"]==a]
        print(a, "renewed close",sum(r["reclose"]>0 for r in rs),"first",sum(r["success"] for r in rs),
              "stable",sum(r["stable"] for r in rs),"stable after second close",
              sum(r["reclose"]>0 and r["stable"] for r in rs))
    (folder/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
