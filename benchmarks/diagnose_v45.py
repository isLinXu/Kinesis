"""Post-validation diagnostics, with one row per paired start and no policy feedback."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent / "results" / "v45"


def status(row):
    if not row["success"]:
        return "failed"
    if row["stable"]:
        return "stable"
    return "lost_hold" if not all(row["post"][:5]) else "lost_retreat"


def gates(row):
    for check, truth in zip(row["preconditions"], row["required_truth"], strict=True):
        decision = "passed" if check[-1] else "blocked"
        yield decision + "_" + {True: "true", False: "false", None: "unknown"}[truth]


def audit(rows):
    statuses = Counter(status(r) for r in rows)
    windows = Counter(str(r["post"].index(False) + 1) for r in rows
                      if r["success"] and not r["stable"])
    events = Counter(k for r in rows for k in gates(r))
    interventions = Counter(k for r in rows for k, v in r["counts"].items() if v)
    return dict(status=statuses, first_loss_step=windows, preconditions=events,
                episodes_with_event=interventions,
                successes_after_retry=sum(r["stable"] and r["retries"] > 0 for r in rows),
                episodes_with_retry=sum(r["retries"] > 0 for r in rows))


def task_randomization(tasks, field, baseline, primary="v45"):
    """Exact two-sided sensitivity test, flipping paired labels by whole task."""
    differences = [v[primary+"_"+field]-v[baseline+"_"+field] for v in tasks.values()]
    distribution = Counter({0: 1})
    for delta in differences:
        updated = Counter()
        for value, weight in distribution.items():
            updated[value+delta] += weight
            updated[value-delta] += weight
        distribution = updated
    extreme = sum(n for v, n in distribution.items() if abs(v) >= abs(sum(differences)))
    return dict(nonzero_tasks=sum(x != 0 for x in differences), p=extreme / 2**len(differences))


def main():
    summary = json.loads((OUT / "summary.json").read_text())
    manifest = (OUT / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != summary["lock"]:
        raise ValueError("Manifest changed")
    rows = []
    for suite, digest in summary["files"].items():
        raw = (OUT / f"{suite}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Revalidate changed suite")
        rows.extend(json.loads(raw)["episodes"])
    idx = {(r["task"], r["init"], r["arm"]): r for r in rows}
    keys = sorted((t, b) for t, b, a in idx if a == "full")
    if len(keys) != 320 or len(idx) != len(rows) or len(rows) != 4320:
        raise ValueError("Incomplete experiment")
    pairs = []
    changes = {"v41":Counter(),"v42":Counter(),"v43":Counter(),"v44":Counter(),"combo":Counter()}
    per_task = {}
    for t, b in keys:
        new = idx[t,b,"full"]
        for name in changes:
            old = idx[t,b,name]
            changes[name][status(old) + " -> " + status(new)] += 1
        stats = per_task.setdefault(t, Counter())
        pair = dict(task=t, stream=b, seed=new["seed"], instruction=new["instruction"])
        for name, row in (("v45", new), ("v41",idx[t,b,"v41"]), ("v42",idx[t,b,"v42"]), ("v43",idx[t,b,"v43"]), ("v44",idx[t,b,"v44"]), ("combo",idx[t,b,"combo"])):
            pair[name] = status(row)
            pair[name+"_steps"] = row["steps"]
            pair[name+"_retries"] = row["retries"]
            pair[name+"_final"] = "".join("?" if v is None else str(int(v)) for v in row["final"])
            for field in ("success", "stable"):
                stats[name+"_"+field] += row[field]
            pair[name+"_gates"] = " ".join(gates(row))
            if name!="v45":
                for field in ("success","stable"):
                    delta = int(new[field])-int(row[field])
                    pair[name+"_"+field+"_delta"] = delta
                    stats[name+"_"+field+"_wins"] += delta>0
                    stats[name+"_"+field+"_losses"] += delta<0
        pairs.append(pair)
    with (OUT / "paired_diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(pairs)
    with (OUT / "drops.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","stream","arm","slot","trigger","drop","reacquired","outcome","first_retry_same_slot","before_any_retry"])
        for row in rows:
            for j,(drop,recovered) in enumerate(row["drops"]):
                if drop is not None:
                    retry = next((t for t,k,phase in row["trace"] if k==j and phase=="retry"),None)
                    writer.writerow([row["task"],row["init"],row["arm"],j,row["trigger"],drop,recovered,
                                     status(row),retry,retry is None or drop<retry])
    with (OUT / "interventions.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","stream","arm","slot","forced_start","first_slide","first_transport_open",
                         "first_release","drop","reacquired","decision_tick","type","risk","confirmed",
                         "gain","uncertainty","grant","outcome"])
        for r in rows:
            for j,(drop,recovered) in enumerate(r["drops"]):
                sliding = next((t for t,k,v in r["slide"] if k==j),None)
                opened = next((t for t,k,p,q in r["openings"] if k==j and p in ("lift","carry")),None)
                released = next((t for t,k,p,q in r["openings"] if k==j and "release" in (p,q)),None)
                events = [[t,*data] for t,k,*data in r["actions43"] if k==j]
                for event in events or [[None]*7]:
                    writer.writerow([r["task"],r["init"],r["arm"],j,r["trigger"],sliding,opened,
                                     released,drop,recovered,*event,status(r)])
    with (OUT/"lifecycle.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","stream","arm","tick","slot","phase","event","gain","sigma","mass",
                         "grant","reacquired","trigger","outcome"])
        for r in rows:
            timeline = [[t,j,p,v,None,None,None,None,None] for t,j,p,v in r["states44"]]
            timeline.extend([t,j,p,"audit_loss",None,None,None,None,u] for t,j,p,u in r["history44"])
            timeline.extend([t,j,p,"decision",v,s,m,b,None] for t,j,p,x,v,s,m,b in r["events44"])
            for row in sorted(timeline,key=lambda a:a[0]):
                writer.writerow([r["task"],r["init"],r["arm"],*row,r["trigger"],status(r)])
    with (OUT/"decisions45.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","stream","arm","tick","slot","phase","held_probability","value",
                         "opening","grant","preceding_loss","trigger","outcome"])
        for r in rows:
            for t,j,phase,p,v,w,b in r["decisions45"]:
                prior = any(k==j and d<t and (u is None or u>=t) for d,k,_,u in r["history44"])
                writer.writerow([r["task"],r["init"],r["arm"],t,j,phase,p,v,w,b,prior,r["trigger"],status(r)])
    with (OUT/"collisions.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","stream","arm","tick","phase","angle","blocked","fallback","x","y","z"])
        for r in rows:
            for t,phase,angle,n,stop,pos in r["plans45"]:
                writer.writerow([r["task"],r["init"],r["arm"],t,phase,angle,n,stop,*pos])
    matched = Counter()
    with (OUT / "verification.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["task","stream","controller","event","step","slot","verdict",
                         "auxiliary","travel_m","near","passed","truth","family","score",
                         "threshold","appearance","distance_m"])
        for t,b in keys:
            for a in ("full","v41","v42","v43","v44","combo"):
                row = idx[t,b,a]
                for i,(check,truth) in enumerate(zip(row["preconditions"],row["required_truth"],strict=True)):
                    review = row["reviews"][i]
                    writer.writerow([t,b,a,i,*check,truth,*review])
            new,old = idx[t,b,"full"],idx[t,b,"v41"]
            if (new["preconditions"] and old["preconditions"] and
                    new["preconditions"][0][1]==old["preconditions"][0][1] and
                    new["required_truth"][0]==old["required_truth"][0]):
                key = (new["required_truth"][0],old["preconditions"][0][-1],new["preconditions"][0][-1])
                matched[str(key)] += 1
    arms = {a: audit([r for r in rows if r["arm"] == a]) for a in sorted({r["arm"] for r in rows})}
    result = dict(first_gate_truth_v41_v45=matched,lock=summary["lock"], transitions=changes, tasks=per_task, arms=arms)
    # Conservative sensitivity analysis. An audit latch can outlive release.
    # Censor after the first policy opening or retry in the same slot.
    timing = {}
    for arm in arms:
        c = Counter()
        for row in rows:
            if row["arm"]!=arm:
                continue
            for j,(drop,recovered) in enumerate(row["drops"]):
                opened = [t for t,k,p,q in row["openings"] if k==j]
                retries = [t for t,k,p in row["trace"] if k==j and p=="retry"]
                transport = [t for t,k,p,q in row["openings"] if k==j and p in ("lift","carry")]
                if transport:
                    c["transport_open"] += 1
                    c["loss_before_transport_open"] += int(drop is not None and drop<min(transport))
                if drop is None:
                    continue
                c["all"] += 1
                if drop<min(opened+retries+[row["steps"]]):
                    c["before_open_or_retry"] += 1
                    c["reacquired"] += int(recovered is not None)
                    c["stable"] += int(row["stable"])
        timing[arm] = c
    result["timing_by_slot"] = timing
    matched_drops = {}
    for arm in ("slip_v41","slip_v42","slip_v43","slip_v44","slip_combo","slip_no_benefit"):
        subset = []
        for t,b in keys:
            if (t,b,arm) not in idx:
                continue
            l,r = idx[t,b,"slip"],idx[t,b,arm]
            trigger = l["trigger"]
            if trigger is None or trigger!=r["trigger"]:
                continue
            if any(j==k and min(a,c)>=trigger for a,j,_,_ in l["history44"]
                   for c,k,_,_ in r["history44"]):
                subset.append((l,r))
        matched_drops[arm] = dict(n=len(subset),**{k:[sum(pair[j][k] for pair in subset) for j in range(2)]
                                                   for k in ("success","stable")})
    result["matched_drops"] = matched_drops
    result["extra_by_stream"] = {b:{a:[sum(r[k] for r in rows if r["init"]==b and r["arm"]==a)
                                      for k in ("success","stable")] for a in arms}
                                 for b in json.loads(manifest)["extra"]}
    result["task_randomization"] = {a:{k: task_randomization(per_task,k,a) for k in ("success","stable")} for a in changes}
    result["combo_randomization"] = {a:{k:task_randomization(per_task,k,a,"combo")
        for k in ("success","stable")} for a in changes if a!="combo"}
    (OUT / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
