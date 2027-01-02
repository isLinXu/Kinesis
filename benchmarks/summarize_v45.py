"""Reject incomplete or unpaired v4.5 records before reading aggregate outcomes."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_lab.protocol_v45 import OUT,BLIND,ARMS,SUITES,HOLDOUT,DATA,CORE,arms,WEIGHTS
from jepa_lab.lifecycle_v44 import approve
from jepa_lab.v45 import authorize
from jepa_lab.protocol_v33 import digest


def validate(suite,rows):
    from benchmarks.run_v45 import horizon,path_for
    index = {(r["task"],r["init"],r["arm"]):r for r in rows}
    expected = {(f"{suite}:{i}",start,arm) for i in range(10) for start in BLIND
                for arm in arms(start)}
    if len(rows)!=len(index) or index.keys()!=expected:
        raise ValueError("Missing, unexpected or duplicate episode")
    starts = {(t,e["stream"]):e for t in range(10)
              for e in json.loads(path_for(suite,t).read_text())["episodes"]}
    for (task,start,arm),r in index.items():
        entry = starts[int(task.split(":")[1]),start]
        ref = index[task,start,"full"]
        other = index[task,BLIND[int(start==BLIND[0])],"full"]
        if (r["seed"]!=entry["seed"] or r["state"]!=entry["sha"] or r["known"]!=(int(task.split(":")[1]) not in HOLDOUT[suite])
                or any(r[k]!=ref[k] for k in ("state","rgb","settled","seed"))
                or r["instruction"]!=other["instruction"] or r["state"]==other["state"]
                or r["settled"]==other["settled"]):
            raise ValueError("Unpaired episodes")
        if (not 10<r["steps"]<=horizon(suite) or type(r["success"])!=bool
                or len(r["post"])!=10*r["success"] or any(type(v)!=bool for v in r["post"])
                or r["stable"]!=(r["success"] and all(r["post"]))):
            raise ValueError("Invalid outcome")
        t = r["trigger"]
        if (t is not None and (not arm.startswith("slip") or not 10<=t<r["steps"])
                or r["forced"]!=(min(8,r["steps"]-t) if t is not None else 0)):
            raise ValueError("Unmatched disturbance")
        c = r["counts"]
        disabled = {"no_physical":("assess",),"no_release":("release44","book45","bottle45"),
                    "no_insert":("plan45",),"no_fine":("book45","bottle45"),"no_book":("book45",),
                    "no_bottle":("bottle45",),"no_recovery":("grant45","deny45"),
                    "friction_no_recovery":("grant45","deny45"),
                    "physical_only":("grant44","brake44","insert44","release44")}
        if len(r["plans45"])!=c.get("plan45",0) or sum(e[4] for e in r["plans45"])!=c.get("blocked45",0):
            raise ValueError("Collision accounting")
        if (len(r["decisions45"])!=c.get("grant45",0)+c.get("deny45",0)
                or sum(e[-1] for e in r["decisions45"])!=c.get("grant45",0)):
            raise ValueError("Recovery accounting")
        for t,j,phase,p,v,w,grant in r["decisions45"]:
            if not 10<=t<r["steps"] or not 0<=p<=1 or grant!=authorize(p,v,w,arm):
                raise ValueError("Recovery gate")
        for t,j,p,y in r["contact45"]:
            if not 10<=t<r["steps"] or not 0<=p<=1 or type(y)!=bool:
                raise ValueError("Contact score")
        if len(r["events44"])!=c.get("grant44",0)+c.get("deny44",0):
            raise ValueError("Event count mismatch")
        for t,j,phase,x,v,s,m,grant in r["events44"]:
            if (not 10<=t<r["steps"] or len(x)!=16 or not np.isfinite([*x,v,s,m]).all()
                    or [t,j,phase,"lost"] not in r["states44"]
                    or grant!=(arm.endswith("no_benefit") or approve(v,s,m))):
                raise ValueError("Invalid recovery authorization")
        for t,j,phase,u in r["history44"]:
            if not 10<=t<r["steps"] or (u is not None and not t<u<r["steps"]):
                raise ValueError("Invalid loss chronology")
        if not arm.endswith("v41") and arm!="no_physical" and len(r["evidence"])!=len(r["preconditions"]):
            raise ValueError("Unmatched physical verification")
        if arm.startswith("friction"):
            if not r["friction"] or r["friction"]!=index[task,start,"friction"]["friction"]:
                raise ValueError("Unmatched friction")
        elif r["friction"]:
            raise ValueError("Unexpected friction change")
        decisions = [a for a in r["actions43"] if a[2]=="recover"]
        if (sum(a[-1] for a in decisions)!=c.get("restart43",0)
                or len(decisions)!=c.get("warn43",0)):
            raise ValueError("Intervention mismatch")
        for t,j,_,risk,confirmed,value,sigma,grant in decisions:
            if (not 10<=t<r["steps"] or not 0<=risk<=1 or sigma<0
                    or grant and not confirmed and arm!="no_confirmation"
                    or grant and not arm.endswith("no_benefit") and value-.5*sigma<=.008):
                raise ValueError("Invalid intervention")
        if len(r["readings"])!=len(r["forces"]) or any(
                np.shape(v)!=(2,4) or not np.isfinite(v).all() for v in r["readings"]):
            raise ValueError("Invalid finger trace")
        for loss,recovered in r["drops"]:
            if loss is not None and not 10<=loss<r["steps"]:
                raise ValueError("Drop outside episode")
            if recovered is not None and (loss is None or not loss<recovered<r["steps"]):
                raise ValueError("Invalid target recovery")
        if (len(r["wrenches"])!=len(r["forces"]) or any(
                np.shape(v)!=(2,6) or not np.isfinite(v).all() for v in r["wrenches"])):
            raise ValueError("Invalid wrench trace")
        if not arm.endswith(("v39","v40")):
            if (len(r["reviews"])!=len(r["preconditions"]) or
                    sum(v[3] is not None for v in r["reviews"])!=c["review41"] or
                    (arm=="fixed" and any(v[2]!=.5 for v in r["reviews"]))):
                raise ValueError("Review mismatch")
        if any(c[key] for key in disabled.get(arm,())):
            raise ValueError("Ablation mismatch")
        if (len(r["forces"])!=len(r["calibration"]) or
                any(not np.isfinite(v) or v<0 for pair in r["forces"] for v in pair) or
                len(r["required_truth"])!=len(r["preconditions"]) or
                len(r["preconditions"])!=c.get("prechecks",0) or
                sum(not v[-1] for v in r["preconditions"])!=c.get("denied",0)):
            raise ValueError("Invalid contact or prerequisite trace")
        if (c["proposed"]!=c["rejected"]+c["mpc_change"]
                or not 0<=c["proposed"]<=c["mpc_calls"] or c["mpc_calls"]!=len(r["uncertainty"])
                or any(not np.isfinite(v) or v<0 for v in r["uncertainty"])
                or any(not np.isfinite(v) or v<0 for pair in r["calibration"] for v in pair)):
            raise ValueError("Invalid intervention accounting")
        if any(not 0<=p<=1 or type(y)!=bool or not (0<=a<6 and 0<=b<6) for p,y,a,b in r["scores"]):
            raise ValueError("Invalid verification sample")
        if any(not 0<=left<=horizon(suite)-10 for _,_,left,_,_ in r["decisions"]):
            raise ValueError("Stage budget mismatch")
        if any(not 0<=score<=1 or type(outcome)!=bool for score,outcome in r["probes"]):
            raise ValueError("Invalid release event")
        if any(remaining!=horizon(suite)-10-step for step,_,_,remaining,_ in r["events"]):
            raise ValueError("Invalid remaining budget")
    for i in range(10):
        if any(len({index[f"{suite}:{i}",b,"full"][k] for b in BLIND})!=len(BLIND)
               for k in ("state","settled","seed")):
            raise ValueError("Repeated start")
    return index


def paired(pairs,key):
    # Resample tasks, retaining all layouts of each sampled task.
    clusters = {}
    for left,right in pairs:
        if (left["task"],left["init"])!=(right["task"],right["init"]):
            raise ValueError("Misaligned comparison")
        clusters.setdefault(left["task"],[]).append(int(left[key])-int(right[key]))
    changes = [x for task in clusters.values() for x in task]
    up,down = changes.count(1),changes.count(-1)
    if not changes:
        return dict(n=0)
    # Matching can retain one start for a task and two for another. Each draw
    # must estimate the same per-start difference as delta, not a mean of means.
    totals = np.array([sum(v) for v in clusters.values()])
    sizes = np.array([len(v) for v in clusters.values()])
    sample = np.random.default_rng(450).choice(len(clusters),(20000,len(clusters)))
    draws = totals[sample].sum(1)/sizes[sample].sum(1)
    return dict(n=len(changes),gained=up,lost=down,delta=float(np.mean(changes)),
                ci95=np.quantile(draws,[.025,.975]).tolist(),
                p=binomtest(up,up+down).pvalue if up+down else 1.)


def contrast(index,keys,left,right):
    from benchmarks.summarize_v38 import metrics
    pairs = [(index[t,b,left],index[t,b,right]) for t,b in keys]
    return dict(left=left,right=right,**{a:metrics([index[t,b,a] for t,b in keys]) for a in (left,right)},
                differences={k:paired(pairs,k) for k in ("success","stable")})


def force_errors(rows):
    probes = [p for r in rows for p in r["forces"]]
    result = {}
    for key,subset in (("all",probes),("loaded",[(p,f) for p,f in probes if f>1.])):
        if subset:
            p,f = np.array(subset).T
            result[key] = dict(n=len(f),mae_N=float(np.abs(f-p).mean()),zero_mae_N=float(f.mean()),
                               rmse_N=float(np.sqrt(((f-p)**2).mean())))
    return result


def main():
    from benchmarks.run_v45 import manifest
    lock = OUT/"manifest.json"
    if json.loads(lock.read_text())!=manifest():
        raise ValueError("Seal mismatch")
    hashes,index,versions = {},{},set()
    train = {ep["sha"] for f in DATA.glob("libero_*.json") for ep in json.loads(f.read_text())["episodes"]}
    for s in SUITES:
        path = OUT/f"{s}.json"
        report = json.loads(path.read_text())
        if report["suite"]!=s or report["lock"]!=digest(lock):
            raise ValueError("Incompatible result")
        index.update(validate(s,report["episodes"]))
        versions.add((report["device"],report["mujoco"]))
        hashes[s] = digest(path)
    if len(versions)!=1 or len({r["instruction"] for r in index.values()})!=40:
        raise ValueError("Mixed runtimes or repeated instruction")
    if any(r["state"] in train for r in index.values()):
        raise ValueError("Training start leak")
    tasks = sorted({t for t,_,_ in index})
    full = [r for r in index.values() if r["arm"]=="full"]
    keys = [(t,b) for t in tasks for b in BLIND]
    first = [(t,b) for t in tasks for b in BLIND[:2]]
    extra = {}
    for a in ARMS[6:]:
        ref = "friction" if a.startswith("friction_") else "slip" if a.startswith("slip_") else "delay" if a.startswith("delay_") else "full"
        extra[a] = contrast(index,first,ref,a)
    matched = {}
    for a in ("slip_combo","slip_v44","slip_v43","slip_v42","slip_v41","slip_no_benefit"):
        same = [(t,b) for t,b in first if index[t,b,"slip"]["trigger"] is not None
                and index[t,b,"slip"]["trigger"]==index[t,b,a]["trigger"]
                and all(index[t,b,k]["was_gripped"] for k in ("slip",a))]
        matched[a] = contrast(index,same,"slip",a)
    stats = json.loads(WEIGHTS.read_text())["stats"]
    groups = {s:[k for k in keys if k[0].startswith(s+":")] for s in SUITES}
    for term,tasks_in_group in {"drawer":("libero_goal:0","libero_goal:3","libero_10:3"),
                                "knob":("libero_goal:7","libero_10:2"),
                                "microwave":("libero_10:9",)}.items():
        groups[term] = [(t,b) for t,b in keys if t in tasks_in_group]
    for name,known in (("known",True),("heldout",False)):
        groups[name] = [(t,b) for t,b in keys if index[t,b,"full"]["known"]==known]
    probes = np.array([w for r in full for w in r["wrenches"]])
    wrench = {}
    for name,section in (("force_N",slice(0,3)),("torque_Nm",slice(3,6))):
        true = probes[:,1,section]
        error = np.linalg.norm(probes[:,0,section]-true,axis=1)
        for key,mask in (("all",np.ones(len(probes),bool)),("loaded",np.linalg.norm(probes[:,1,:3],axis=1)>1)):
            wrench[name+"_"+key] = dict(n=int(mask.sum()),mean=float(error[mask].mean()),
                                         zero=float(np.linalg.norm(true[mask],axis=1).mean()),
                                         p95=float(np.quantile(error[mask],.95)))
    tips = {}
    probes = np.array([pair for r in full for pair in r["readings"]])
    for i,name in enumerate(("left","right")):
        pred,true = probes[:,0,i],probes[:,1,i]
        slip = probes[:,1,i+2]>.03
        prob = probes[:,0,i+2]
        tips[name] = dict(n=len(pred),mae=float(np.abs(pred-true).mean()),zero=float(true.mean()),
                          loaded=int((true>.1).sum()),loaded_mae=float(np.abs(pred-true)[true>.1].mean()),
                          loaded_zero=float(true[true>.1].mean()),slip=int(slip.sum()),
                          brier=float(((slip-prob)**2).mean()),zero_brier=float(slip.mean()))
    drops = {}
    for a in ARMS:
        cases = [r for r in index.values() if r["arm"]==a and any(t is not None for t,_ in r["drops"])]
        drops[a] = dict(n=len(cases),reacquired=sum(any(k is not None for _,k in r["drops"]) for r in cases),
                        success=sum(r["success"] for r in cases),stable=sum(r["stable"] for r in cases))
    slip = {}
    for arm in ("full","slip","friction"):
        rows = [r for r in index.values() if r["arm"]==arm]
        p,y = np.array([v for r in rows for v in r["slip_scores"]]).T
        slip[arm] = dict(n=len(p),positive=int(y.sum()),episodes=sum(bool(r["slide"]) for r in rows),
                         brier=float(np.mean((p-y)**2)),zero=float(y.mean()))
    lifecycle = {}
    for arm in ARMS:
        subset = [r for r in index.values() if r["arm"]==arm]
        events = [e for r in subset for e in r["history44"]]
        grants = [(r,t,j) for r in subset for t,j,*rest in r["events44"]+r["decisions45"] if rest[-1]]
        lifecycle[arm] = dict(loss=len(events),lift=sum(p=="lift" for t,j,p,u in events),
            regained=sum(u is not None for t,j,p,u in events),
            episodes=sum(bool(r["history44"]) for r in subset),
            stable=sum(r["stable"] and bool(r["history44"]) for r in subset),
            grants=len(grants),preceded=sum(any(k==j and d<t and (u is None or u>=t)
                for d,k,p,u in r["history44"]) for r,t,j in grants))
    contact45 = {}
    for arm in ("full","delay","slip","friction"):
        rows = [r for r in index.values() if r["arm"]==arm]
        p,y = np.array([(p,y) for r in rows for t,j,p,y in r["contact45"]]).T
        decisions = [(r,t,j,b) for r in rows for t,j,phase,prob,v,w,b in r["decisions45"]]
        contact45[arm] = dict(n=len(y),positive=int(y.sum()),brier=float(np.mean((p-y)**2)),
            constant=float(np.var(y)),accuracy=float(np.mean((p>=.5)==y)),candidates=len(decisions),
            grants=sum(b for r,t,j,b in decisions),prior=sum(b and any(j==k and d<t and (u is None or u>=t)
                for d,k,_,u in r["history44"]) for r,t,j,b in decisions))
    result = dict(contact45=contact45,combo={a:contrast(index,keys,"combo",a) for a in CORE[1:-1]},
                  combo_robust={p:{a:contrast(index,first,p+"_combo",p+"_"+a) for a in CORE[1:-1]}
                                for p in ("delay","slip","friction")},lifecycle=lifecycle,slip=slip,tips=tips,drops=drops,files=hashes,lock=digest(lock),runtime=versions.pop(),episodes=len(index),
                  steps=sum(r["steps"] for r in index.values()),post=sum(len(r["post"]) for r in index.values()),
                  reset_retries=sum(r["reset_retries"] for r in index.values()),
                  primary={a:contrast(index,keys,"full",a) for a in CORE[1:]},wrench=wrench,extra=extra,matched=matched,
                  groups={k:{a:contrast(index,v,"full",a) for a in CORE[1:]} for k,v in groups.items()},
                  training=stats,force=force_errors(full))
    (OUT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    with (OUT/"tasks.csv").open("w",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        fields = [(b,a) for b in BLIND for a in arms(b)]
        writer.writerow(["task","instruction","known"]+[f"{a}_{i}" for i,a in fields])
        def outcome(r):
            return "stable" if r["stable"] else "transient" if r["success"] else "failed"
        for t in tasks:
            r = index[t,BLIND[0],"full"]
            writer.writerow([t,r["instruction"],r["known"]]+[outcome(index[t,i,a]) for i,a in fields])
    print("Validated",len(index),"episodes across",len(tasks),"tasks")


if __name__=="__main__":
    main()
