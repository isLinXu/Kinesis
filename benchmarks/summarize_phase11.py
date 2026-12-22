"""Paired gate: never promote under false success, regression or unsupported benefit."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def summarize(rows):
    pairs = {}
    for r in rows:
        pair = pairs.setdefault((r["seed"],r["selection"],r["fault"]),{})
        if r["mode"] in pair:
            raise ValueError("Duplicate observation")
        pair[r["mode"]] = r
    if not pairs or any(set(p)!={"contact","risk"} for p in pairs.values()):
        raise ValueError("Incomplete pairs")
    common = [p for p in pairs.values() if all(x["success"] and x["settled"] for x in p.values())]
    result = dict(count=len(pairs),shared=len(common))
    for mode in ("risk","contact"):
        arm=[p[mode] for p in pairs.values()]
        result[mode]=dict(success=sum(r["success"] for r in arm),
            false_success=sum(r["success"] and not r["settled"] for r in arm),
            failures=[dict(seed=r["seed"],reason=r["reason"]) for r in arm if not r["success"]],
            retries=sum(bool(r.get("retry")) for r in arm),
            gentle=sum((r["lift_choice"] or {}).get("limit")==.007 for r in arm),
            shared_means={k:mean(p[mode][k] for p in common) for k in
                          ("steps","peak_n","actual_mm")} if common else {})
    result["rescued"] = [k[0] for k,p in pairs.items() if p["contact"]["success"] and not p["risk"]["success"]]
    result["regressions"] = [k[0] for k,p in pairs.items() if not p["contact"]["success"] and p["risk"]["success"]]
    a,b=result["risk"],result["contact"]
    result["decision"]="retain"
    if b["false_success"] or result["regressions"]:
        result["decision"]="reject"
    elif (common and b["success"]>a["success"] and
          b["shared_means"]["steps"]<=a["shared_means"]["steps"]*1.10 and
          b["shared_means"]["peak_n"]<=a["shared_means"]["peak_n"]*1.05 and
          b["shared_means"]["actual_mm"]<=a["shared_means"]["actual_mm"]+.5):
        result["decision"]="candidate"
    interaction=[r["interaction"] for r in rows if "interaction" in r]
    n=sum(x["n"] for x in interaction)
    if n:
        result["prediction"] = dict(n=n,**{key:math.sqrt(sum(x[key+"_sse"] for x in interaction)/n)
            for key in ("rigid","relative","previous","force")})
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    reports={k:summarize(json.loads((args.folder/(k+".json")).read_text()))
             for k in ("paired","confirmation","recovery")}
    # Deliberately induced grip interruption cannot qualify a model for default use.
    reports["default"]="candidate" if all(reports[k]["decision"]=="candidate"
                                        for k in ("paired","confirmation")) else "retain"
    with (args.folder/"summary.json").open("x") as f:
        json.dump(reports,f,indent=2,allow_nan=False)
