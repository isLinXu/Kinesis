"""Read-only validation of the three matched policies, including original v3.7 records."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"benchmarks/results/v37_paired"
ORIGINAL = OUT.parent/"v37"
ARMS = ("v36","fusion","full")
STARTS = (40,45)
SUITES = ("libero_spatial","libero_object","libero_goal","libero_10")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate(rows, plan):
    pairs = {(f"{s}:{tid}",i):{} for s in SUITES for tid in range(10) for i in STARTS}
    for r in rows:
        task,i,arm = r["task"],r["init"],r["arm"]
        group = pairs.get((task,i))
        if group is None or arm not in ARMS or arm in group:
            raise ValueError(f"Duplicate or unexpected row {task} {i} {arm}")
        s,n = task.split(":")
        if (r["seed"]!=37000+i or r["known"]!=(int(n) not in plan["holdout"][s])
                or not 10<r["steps"]<=plan["budgets"][s] or r["forced"]!=0
                or r["trigger"] is not None or type(r["success"])!=bool
                or type(r["stable"])!=bool or len(r["post"])!=10*r["success"]
                or any(type(x)!=bool for x in r["post"])
                or r["stable"]!=(r["success"] and all(r["post"]))):
            raise ValueError(f"Invalid outcome or protocol {task} {i} {arm}")
        group[arm] = r
    for key,g in pairs.items():
        if set(g)!=set(ARMS):
            raise ValueError(f"Incomplete match {key}")
        for k in ("state","rgb","settled","seed","instruction","known"):
            if len({r[k] for r in g.values()})!=1:
                raise ValueError(f"Mismatch in {k} for {key}")
    for task,i in pairs:
        a,b = (pairs[task,j]["full"] for j in STARTS)
        if a["instruction"]!=b["instruction"] or a["state"]==b["state"] or a["settled"]==b["settled"]:
            raise ValueError(f"Repeated start or changed instruction {task}")
    if len({g["full"]["instruction"] for g in pairs.values()})!=40:
        raise ValueError("Expected 40 distinct instructions")
    return pairs


def load():
    lock = OUT/"manifest.json"
    spec = json.loads(lock.read_text())
    parent = ORIGINAL/"manifest.json"
    plan = json.loads(parent.read_text())
    if (spec["parent"]!=digest(parent) or spec["driver"]!=digest(ROOT/"benchmarks/paired_v37.py")
            or spec["fusion"]!=digest(ROOT/"jepa_lab/fusion_v36.py")
            or spec["extra"]!={"v36":[45],"fusion":[40,45]} or tuple(spec["starts"])!=STARTS):
        raise ValueError("Supplement seal mismatch")
    rows,platforms = [],set()
    for suite in SUITES:
        path = ORIGINAL/f"{suite}.json"
        if digest(path)!=spec["sources"][suite]:
            raise ValueError(f"Changed original {suite}")
        data = json.loads(path.read_text())
        if data["lock"]!=spec["parent"] or data["suite"]!=suite:
            raise ValueError("Original seal mismatch")
        platforms.add((data["device"],data["mujoco"]))
        rows.extend(r for r in data["episodes"] if r["arm"] in ("full","v36"))
    for path in sorted(OUT.glob("libero*.json")):
        r = json.loads(path.read_text())
        if (r["lock"]!=digest(lock) or r["init"] not in spec["extra"].get(r["arm"],[])
                or path.stem!=f'{r["task"].replace(":","_")}_{r["init"]}_{r["arm"]}'):
            raise ValueError(f"Unexpected supplemental input {path}")
        platforms.add((r["device"],r["mujoco"]))
        rows.append(r)
    if len(platforms)!=1:
        raise ValueError("Mixed runtimes")
    return validate(rows,plan)


def contrast(groups,arm,metric):
    # Randomize signs at the instruction level, preserving dependence between starts.
    totals = Counter()
    delta = []
    for (task,_),group in groups.items():
        gap = int(group["full"][metric])-int(group[arm][metric])
        totals[task] += gap
        delta.append(gap)
    dist = Counter({0:1})
    for gap in totals.values():
        new = Counter()
        for value,count in dist.items():
            new[value+gap] += count
            new[value-gap] += count
        dist = new
    tail = sum(n for value,n in dist.items() if abs(value)>=abs(sum(delta)))
    return dict(gains=delta.count(1),losses=delta.count(-1),pp=100*sum(delta)/len(delta),
                task_flip_p=tail/sum(dist.values()))


def stats(groups):
    out = dict(n=len(groups))
    for a in ARMS:
        rows = [g[a] for g in groups.values()]
        out[a] = dict(success=sum(r["success"] for r in rows),stable=sum(r["stable"] for r in rows),
                      reached_tasks=len({r["task"] for r in rows if r["stable"]}),
                      steps=sum(r["steps"] for r in rows),retries=sum(r["retries"] for r in rows),
                      final_predicates=sum(x is True for r in rows for x in r["final"]),
                      predicates=sum(x is not None for r in rows for x in r["final"]))
        if a!="full":
            out[a]["v37_minus"] = {m:contrast(groups,a,m) for m in ("success","stable")}
    return out


def main():
    pairs = load()
    groups = {"all":pairs}
    for s in SUITES:
        groups[s] = {k:v for k,v in pairs.items() if k[0].startswith(s+":")}
    for i in STARTS:
        groups[str(i)] = {k:v for k,v in pairs.items() if k[1]==i}
    for name,known in (("known",True),("heldout",False)):
        groups[name] = {k:v for k,v in pairs.items() if v["full"]["known"]==known}
    report = {name:stats(g) for name,g in groups.items()}
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        fields = ("success","stable","steps","retries")
        writer.writerow(["task","start","instruction","known"]+
                        [a+"_"+m for a in ("LearnedServo","FusionServo","SearchServo") for m in fields])
        for (task,i),g in pairs.items():
            writer.writerow([task,i,g["full"]["instruction"],g["full"]["known"]]+
                            [int(g[a][m]) for a in ARMS for m in fields])
    for k,s in report.items():
        print(k,s["n"],[(s[a]["success"],s[a]["stable"]) for a in ARMS])


if __name__=="__main__":
    main()
