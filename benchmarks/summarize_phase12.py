"""Check common task coverage and report prediction and recovery separately."""
from pathlib import Path
import json
from statistics import mean
from benchmarks.course_phase12 import gate


def summarize(root):
    def load(name):
        return json.loads((root/(name+".json")).read_text())
    rows=load("paired")
    arms=("baseline","prediction_only","candidate")
    paired={}
    for r in rows:
        k=(r["seed"],r["selection"],r["fault"])
        group=paired.setdefault(k,{})
        if r["policy"] in group or r["motion_authorized"]:
            raise ValueError("Invalid or duplicate trial")
        group[r["policy"]]=r
    if not paired or any(set(g)!=set(arms) for g in paired.values()):
        raise ValueError("Unpaired experiment")
    common=[g for g in paired.values() if all(r["success"] and r["settled"] for r in g.values())]
    report={}
    for arm in arms:
        group=[g[arm] for g in paired.values()]
        report[arm]=dict(count=len(group),success=sum(r["success"] for r in group),
            false_successes=sum(r["success"] and not r["settled"] for r in group),
            common_steps=mean(g[arm]["steps"] for g in common) if common else None,
            completed_after_drop=sum(r["success"] and r["fault"]=="drop" for r in group))
    course=load("course/course")
    results=load("course/evaluation")["results"]
    if {k[0] for k in paired}&{r["seed"] for r in results}:
        raise ValueError("Evaluation seed reuse")
    stability=load("stability")
    # Recovery eligibility and standalone speed selection have different endpoints.
    speed=all(r["selected"]>=max(r["normal"],r["gentle"]) and r["brier"]<r["constant_brier"]
              for r in stability.values())
    return dict(arms=report,common=len(common),resume=gate(course,results),
                speed="candidate" if speed else "retain",automatic_deployment=False)


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]/"benchmarks/results/phase12"
    summary=summarize(root)
    with (root/"summary.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(summary)
