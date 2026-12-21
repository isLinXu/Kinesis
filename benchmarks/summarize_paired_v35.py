"""Verify all matched rollout inputs before computing any aggregate scores."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "v35_paired"
ARMS = ("v34", "v35")


def validate(plan, lock, documents):
    expected = {(f"{suite}:{task}", start, "standard")
                for suite in plan["budgets"] for task in range(10)
                for start in plan["starts"]["standard"]}
    expected.update((f"{suite}:{task}", start, kind)
                    for suite, task in plan["probes"] for kind in ("view", "yaw")
                    for start in plan["starts"][kind])
    table = {}
    platforms = set()
    for doc in documents:
        a,b = (doc["results"][arm] for arm in ARMS)
        task = doc["task"]
        suite = task.split(":")[0]
        key = task,a["init"],doc["condition"]
        if doc["lock"] != lock or key not in expected or key in table:
            raise ValueError(f"Invalid or duplicate pair {key}")
        if any(a[k]!=b[k] for k in ("state","init","seed","settled","rgb")):
            raise ValueError(f"Mismatched start {key}")
        platforms.add((doc["device"],doc["mujoco"]))
        for row in (a,b):
            success = row["success"]
            if (type(success)!=bool or any(type(v)!=bool for v in row["post"])
                    or len(row["post"]) != plan["post"]*success
                    or row["stable"] != (success and all(row["post"]))
                    or row["seed"] != 35000+key[1]
                    or not 10 < row["steps"] <= plan["budgets"][suite]):
                raise ValueError(f"Invalid outcomes {key}")
        table[key] = doc
    if table.keys()!=expected or len(platforms)!=1:
        raise ValueError(f"Incomplete coverage or platform mismatch: {len(expected-table.keys())} missing")
    for (task,start,kind),doc in table.items():
        ref = table[task,start,"standard"]
        if doc["instruction"]!=ref["instruction"] or doc["bank"]!=ref["bank"]:
            raise ValueError("Prompt mismatch")
        base,probe = [d["results"]["v34"] for d in (ref,doc)]
        if base["state"]!=probe["state"] or (kind!="standard" and base["rgb"]==probe["rgb"]):
            raise ValueError(f"Stress test did not alter the image: {task} {kind}")
        if kind=="view" and base["settled"]!=probe["settled"]:
            raise ValueError(f"Camera change altered robot state: {task}")
        if kind=="yaw" and base["settled"]==probe["settled"]:
            raise ValueError(f"Yaw perturbation ineffective: {task}")
    for task in {t for t,_,_ in table}:
        rows = [table[task,i,"standard"] for i in plan["starts"]["standard"]]
        if len({r["results"]["v34"]["state"] for r in rows})!=len(rows):
            raise ValueError(f"Repeated state {task}")
        if len({(r["instruction"],r["bank"]) for r in rows})!=1:
            raise ValueError(f"Inconsistent instruction {task}")
    return table


def stats(docs):
    result = {"n":len(docs)}
    for arm in ARMS:
        rows = [d["results"][arm] for d in docs]
        result[arm] = {k:sum(r[k] for r in rows) for k in (
            "success","stable","retries","steps","returns","brakes","alignments")}
        result[arm]["last"] = sum(bool(r["post"] and r["post"][-1]) for r in rows)
        result[arm]["recovered"] = sum(r["stable"] and r["retries"]>0 for r in rows)
        result[arm]["retry_episodes"] = sum(bool(r["retries"]) for r in rows)
    both = [d for d in docs if all(d["results"][arm]["success"] for arm in ARMS)]
    result["common_success"] = len(both)
    for arm in ARMS:
        result[arm]["post_common"] = [
            sum(d["results"][arm]["post"][i] for d in both) for i in range(10)]
    for k in ("success","stable"):
        result[k+"_pairs"] = dict(Counter(
            "".join(str(int(d["results"][a][k])) for a in ARMS) for d in docs))
    return result


def main():
    raw = (OUT/"manifest.json").read_bytes()
    plan = json.loads(raw)
    docs = [json.loads(p.read_text()) for p in sorted(OUT.glob("libero*.json"))]
    source = OUT.parents[1]
    driver = hashlib.sha256((source/"retry_paired_v35.py").read_bytes()).hexdigest()
    if any(doc.get("fresh_scene_driver",driver)!=driver for doc in docs):
        raise ValueError("Fresh scene driver changed")
    edge = hashlib.sha256((source/"edge_paired_v35.py").read_bytes()).hexdigest()
    if any(d["edge_driver"]!=edge or d["task"]!="libero_10:9" for d in docs if "edge_driver" in d):
        raise ValueError("Unexpected boundary fallback")
    for name,stamp in plan["files"].items():
        matches = [p for p in [source/name,source/"official"/name,
                   source.parent/"jepa_lab"/name,source.parent/"jepa_lab/checkpoints"/name]
                   if p.is_file()]
        if not matches and name.endswith(".pt"):
            continue  # Published logs can be inspected without local weight files.
        if len(matches)!=1 or hashlib.sha256(matches[0].read_bytes()).hexdigest()!=stamp:
            raise ValueError(f"Changed input {name}")
    table = validate(plan, hashlib.sha256(raw).hexdigest(), docs)
    standard = [d for d in table.values() if d["condition"]=="standard"]
    groups = {"standard":standard}
    groups["without_edge"] = [d for d in standard if "edge_driver" not in d]
    for suite in plan["budgets"]:
        groups[suite] = [d for d in standard if d["task"].startswith(suite+":")]
    for bank in ("native","extended","held_out"):
        groups[bank] = [d for d in standard if d["bank"]==bank]
    if [len(groups[k]) for k in ("native","extended","held_out")] != [16,48,16]:
        raise ValueError("Unexpected prompt coverage")
    for kind in ("standard","view","yaw"):
        groups["probe_"+kind] = [table[f"{s}:{i}",38,kind] for s,i in plan["probes"]]
    summary = {k:stats(v) for k,v in groups.items()}
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (OUT/"paired.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        fields = ("success","stable","steps","retries","returns","brakes")
        writer.writerow(["task","start","condition","bank","instruction"]+
                        [a+"_"+k for a in ARMS for k in fields])
        for key,d in sorted(table.items()):
            writer.writerow([*key,d["bank"],d["instruction"]]+[
                int(d["results"][a][k]) for a in ARMS for k in fields])
    for k,r in summary.items():
        print(k,r["n"],[(r[a]["success"],r[a]["stable"]) for a in ARMS])





def check_regrasp(carry=False):
    """Only compare the four attempted disturbances if all arms reached the trigger."""
    name, prefix, starts, phase, duration = (
        ("carry", "carry", (39,42), "carry", 10) if carry else
        ("regrasp", "basket", (38,47), "lift", 5))
    out = OUT/name
    lock = hashlib.sha256((OUT/"manifest.json").read_bytes()).hexdigest()
    files = [out/f"{prefix}_{t}_{i}.json" for t in (0,1) for i in starts]
    driver = hashlib.sha256((OUT.parents[1]/f"{name}_v35.py").read_bytes()).hexdigest()
    guard = hashlib.sha256((OUT.parents[2]/f"jepa_lab/{name}_v35.py").read_bytes()).hexdigest()
    summary = {}
    for path in files:
        d = json.loads(path.read_text())
        a = d["results"]
        if (d["lock"]!=lock or d["driver"]!=driver or d["guard"]!=guard
                or set(a)!={"v34","v35","guard"}):
            raise ValueError("Intervention protocol mismatch")
        _,task,start = path.stem.split("_")
        reference_start = 38 if carry else start
        clean = json.loads((OUT/f"libero_10_{task}_{reference_start}_standard.json").read_text())
        if d["task"]!=clean["task"] or d["instruction"]!=clean["instruction"]:
            raise ValueError("Wrong task")
        for policy,r in a.items():
            ref = a["v34"] if carry else clean["results"]["v34"]
            if r["init"]!=int(start) or r["seed"]!=35000+int(start):
                raise ValueError("Unexpected intervention start")
            if any(r[k]!=ref[k] for k in ("state","seed","init","settled","rgb")):
                raise ValueError(f"Different initial state {path}")
            if (r["events"].get("forced")!=duration or len(r["post"])!=10*r["success"]
                    or r["stable"]!=(r["success"] and all(r["post"])) or r["steps"]>460):
                raise ValueError(f"Invalid intervention {policy} {path}")
            entered = next(t for t,j,p in r["trace"] if j==1 and p==phase)
            if r["events"]["trigger"] != entered-10+4:
                raise ValueError("Wrong intervention phase")
            # A retry may coincide with an object falling into the basket.
            # Count a new close command separately from switching to retry.
            closes = sum(j==1 and p=="close" and t>=r["events"]["trigger"]+10
                         for t,j,p in r["trace"])
            summary.setdefault(policy,[]).append(dict(task=d["task"],start=int(start),
                subsequent_close_phases=closes,
                **{k:r[k] for k in ("events","success","stable","retries","steps")}))
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    return summary


if __name__=="__main__":
    main()
    if (OUT/"regrasp").exists():
        check_regrasp()
    if (OUT/"carry").exists():
        check_regrasp(carry=True)
