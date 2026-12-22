"""Read-only validation of the three matched policies, including original v4.0 records."""
from benchmarks.summarize_paired_v37 import contrast
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"benchmarks/results/v40_paired"
ORIGINAL = OUT.parent/"v40"
ARMS = ("fusion","v39","full")
STARTS = tuple(range(410,416))
SUITES = ("libero_spatial","libero_object","libero_goal","libero_10")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def validate(rows, plan, resets):
    pairs = {(f"{s}:{tid}",i):{} for s in SUITES for tid in range(10) for i in STARTS}
    for r in rows:
        task,i,arm = r["task"],r["init"],r["arm"]
        group = pairs.get((task,i))
        if group is None or arm not in ARMS or arm in group:
            raise ValueError(f"Duplicate or unexpected row {task} {i} {arm}")
        s,n = task.split(":")
        entry = resets[task,i]
        if (r["seed"]!=entry["seed"] or r["state"]!=entry["sha"]
                or r["instruction"]!=entry["instruction"] or r["known"]!=(int(n) not in plan["holdout"][s])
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
    for task in {t for t,_ in pairs}:
        runs = [pairs[task,j]["full"] for j in STARTS]
        if (len({r["instruction"] for r in runs})!=1 or
                any(len({r[k] for r in runs})!=len(STARTS) for k in ("state","settled"))):
            raise ValueError(f"Repeated start or changed instruction {task}")
    if len({g["full"]["instruction"] for g in pairs.values()})!=40:
        raise ValueError("Expected 40 distinct instructions")
    if len({r["sha"] for r in resets.values()})!=240 or len({r["seed"] for r in resets.values()})!=240:
        raise ValueError("Duplicate states")
    return pairs


def load():
    lock = OUT/"manifest.json"
    spec = json.loads(lock.read_text())
    parent = ORIGINAL/"manifest.json"
    plan = json.loads(parent.read_text())
    if spec!=dict(parent=digest(parent), driver=digest(ROOT/"benchmarks/paired_v40.py"),
                  fusion=digest(ROOT/"jepa_lab/fusion_v36.py"),
                  helper=digest(ROOT/"benchmarks/paired_v38.py"),
                  extra={"fusion":list(STARTS)},shards=2):
        raise ValueError("Supplement seal mismatch")
    summary = json.loads((ORIGINAL/"summary.json").read_text())
    if summary["episodes"]!=960 or summary["lock"]!=spec["parent"]:
        raise ValueError("First validate all 960 original records")
    rows,platforms,resets = [],set(),{}
    for suite in SUITES:
        path = ORIGINAL/f"{suite}.json"
        if digest(path)!=summary["files"][suite]:
            raise ValueError(f"Changed original {suite}")
        data = json.loads(path.read_text())
        if data["lock"]!=spec["parent"] or data["suite"]!=suite:
            raise ValueError("Original seal mismatch")
        platforms.add((data["device"],data["mujoco"]))
        rows.extend(r for r in data["episodes"] if r["arm"] in ("full","v39"))
        for tid in range(10):
            file = ORIGINAL/"starts"/f"{suite}_{tid}.json"
            if digest(file)!=plan["starts"][file.name]:
                raise ValueError(f"Changed reset {file.name}")
            source = json.loads(file.read_text())
            for entry in source["episodes"]:
                resets[f"{suite}:{tid}",entry["stream"]] = dict(
                    sha=entry["sha"],seed=entry["seed"],instruction=source["language"])
    for path in sorted(OUT.glob("libero*.json")):
        r = json.loads(path.read_text())
        if (r["lock"]!=digest(lock) or r["init"] not in spec["extra"].get(r["arm"],[])
                or path.stem!=f'{r["task"].replace(":","_")}_{r["init"]}_{r["arm"]}'):
            raise ValueError(f"Unexpected supplemental input {path}")
        platforms.add((r["device"],r["mujoco"]))
        rows.append(r)
    if len(platforms)!=1:
        raise ValueError("Mixed runtimes")
    return validate(rows,plan,resets)


def shared_success(groups, arm):
    """Compare release checks on starts where both policies first solved the task."""
    runs = [g for g in groups.values() if g[arm]["success"] and g["full"]["success"]]
    return dict(n=len(runs),baseline=sum(g[arm]["stable"] for g in runs),
                candidate=sum(g["full"]["stable"] for g in runs),
                gained=sum(g["full"]["stable"] and not g[arm]["stable"] for g in runs),
                lost=sum(g[arm]["stable"] and not g["full"]["stable"] for g in runs))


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
            out[a]["shared_success"] = shared_success(groups,a)
            out[a]["v40_minus"] = {m:contrast(groups,a,m) for m in ("success","stable")}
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
    with (OUT/"tasks.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","instruction"]+[a+"_"+m for a in ARMS for m in ("success","stable")])
        for task in sorted({t for t,_ in pairs}):
            runs = [pairs[task,i] for i in STARTS]
            writer.writerow([task,runs[0]["full"]["instruction"]]+
                            [sum(r[a][m] for r in runs) for a in ARMS for m in ("success","stable")])
    (OUT/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        fields = ("success","stable","steps","retries")
        writer.writerow(["task","stream","seed","instruction","known"]+
                        [a+"_"+m for a in ("FusionServo","Adaptive","ContactServo") for m in fields])
        for (task,i),g in pairs.items():
            writer.writerow([task,i,g["full"]["seed"],g["full"]["instruction"],g["full"]["known"]]+
                            [int(g[a][m]) for a in ARMS for m in fields])
    for k,s in report.items():
        print(k,s["n"],[(s[a]["success"],s[a]["stable"]) for a in ARMS])


if __name__=="__main__":
    main()
