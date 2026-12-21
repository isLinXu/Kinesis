"""Validate complete four-way matches before reading out aggregate outcomes."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"benchmarks/results/v36_paired"
ARMS = ("placement","open","learned","fusion")
STARTS = (35,36)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def validate(plan, lock, frozen, records):
    if tuple(plan["starts"])!=STARTS or tuple(plan["arms"])!=ARMS:
        raise ValueError("Unexpected protocol")
    keys = {(f"{suite}:{tid}",i) for suite in plan["budgets"] for tid in range(10) for i in STARTS}
    pairs = {key:{} for key in keys}
    platforms = set()
    for r in records:
        key = r["task"],r["init"]
        a = r["arm"]
        if key not in pairs or a not in ARMS or a in pairs[key]:
            raise ValueError(f"Unexpected or duplicate record {key} {a}")
        suite,n = key[0].split(":")
        if (r["lock"]!=lock or r["candidate"]!=(frozen if a=="fusion" else None)
                or r["seed"]!=plan["seed"]+key[1] or r["known"]!=(int(n) not in plan["holdout"][suite])):
            raise ValueError(f"Protocol mismatch {key} {a}")
        platforms.add((r["device"],r["mujoco"]))
        if (type(r["success"])!=bool or type(r["stable"])!=bool or
                len(r["post"])!=10*r["success"] or any(type(x)!=bool for x in r["post"])
                or r["stable"]!=(r["success"] and all(r["post"]))
                or not 10<r["steps"]<=plan["budgets"][suite]):
            raise ValueError(f"Invalid outcome {key} {a}")
        pairs[key][a] = r
    if len(platforms)!=1 or any(set(group)!=set(ARMS) for group in pairs.values()):
        raise ValueError("Incomplete matches or mixed platforms")
    for (task,i),group in pairs.items():
        for k in ("instruction","known","state","rgb","settled","seed"):
            if len({r[k] for r in group.values()})!=1:
                raise ValueError(f"Mismatch {task} {i} {k}")
        ref = group["open"]
        other = pairs[task,STARTS[1] if i==STARTS[0] else STARTS[0]]["open"]
        if (ref["instruction"]!=other["instruction"] or ref["state"]==other["state"]
                or ref["settled"]==other["settled"]):
            raise ValueError(f"Repeated state or changed prompt {task}")
    return dict(sorted(pairs.items()))


def contrast(groups,arm,field):
    # Flip both starts of a task together. Do not count them as independent tasks.
    totals = Counter()
    delta = []
    for (task,_),rs in groups.items():
        gap = int(rs["fusion"][field])-int(rs[arm][field])
        totals[task] += gap
        delta.append(gap)
    dist = Counter({0:1})
    for d in totals.values():
        new = Counter()
        for value,n in dist.items():
            new[value+d] += n
            new[value-d] += n
        dist = new
    tail = sum(n for v,n in dist.items() if abs(v)>=abs(sum(delta)))
    return dict(gain=delta.count(1),loss=delta.count(-1),pp=100*sum(delta)/len(delta),
                task_flip_p=tail/sum(dist.values()))


def stats(groups):
    result = {"n":len(groups)}
    for a in ARMS:
        rs = [b[a] for b in groups.values()]
        retry = [r for r in rs if r["retries"]]
        totals = Counter()
        for r in rs:
            totals.update(r["counts"])
        result[a] = dict(success=sum(r["success"] for r in rs),stable=sum(r["stable"] for r in rs),
                        last=sum(bool(r["post"] and r["post"][-1]) for r in rs),
                        tasks=len({r["task"] for r in rs if r["stable"]}),
                        steps=sum(r["steps"] for r in rs),retry_episodes=len(retry),
                        retries=sum(r["retries"] for r in retry),stable_after_retry=sum(r["stable"] for r in retry),
                        counts=totals)
        if a!="fusion":
            result[a]["fusion_minus"] = {k:contrast(groups,a,k) for k in ("success","stable")}
    return result


def load():
    plan = json.loads((OUT/"manifest.json").read_text())
    lock = digest(OUT/"manifest.json")
    extra = json.loads((OUT/"candidate.json").read_text())
    if extra!={"lock":lock,"code":digest(ROOT/"jepa_lab/fusion_v36.py")}:
        raise ValueError("Changed fusion code")
    for name,h in plan["files"].items():
        choices = [ROOT/"benchmarks"/name,ROOT/"jepa_lab"/name,ROOT/"jepa_lab/checkpoints"/name,
                   OUT.parent/"v36"/name]
        if not any(p.is_file() and digest(p)==h for p in choices):
            raise ValueError(f"Missing or modified {name}")
    paths = sorted(OUT.glob("libero_*.json"))
    pairs = validate(plan,lock,digest(OUT/"candidate.json"),[json.loads(p.read_text()) for p in paths])
    if len(pairs)!=80 or len({g["open"]["instruction"] for g in pairs.values()})!=40:
        raise ValueError("Incomplete coverage")
    return pairs


def main():
    pairs = load()
    groups = {"all":pairs}
    for suite in sorted({task.split(":")[0] for task,_ in pairs}):
        groups[suite] = {k:g for k,g in pairs.items() if k[0].startswith(suite+":")}
    for name,test in (("held_out",lambda r:not r["known"]),("known",lambda r:r["known"]),
                      ("multi",lambda r:len(r["end_mm"])>1)):
        groups[name] = {k:g for k,g in pairs.items() if test(g["open"])}
    summary = {name:stats(g) for name,g in groups.items()}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    with (OUT/"paired.csv").open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        fields = ("success","stable","steps","retries")
        w.writerow(["task","start","instruction","known"]+[a+"_"+k for a in ARMS for k in fields])
        for (task,i),rs in pairs.items():
            w.writerow([task,i,rs["open"]["instruction"],rs["open"]["known"]]+
                       [int(rs[a][k]) for a in ARMS for k in fields])
    for g,s in summary.items():
        print(g,s["n"],[(s[a]["success"],s[a]["stable"]) for a in ARMS])


if __name__=="__main__":
    main()
