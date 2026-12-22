"""Run paired closed-loop Studio tasks against a frozen contact memory."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_phase4 import PROGRAM
from rua.config import RUAConfig
from rua.runtime import RUARuntime
from rua.tactile import LiftBank, compare
from rua.episode import replay


def trial(x, policy, *, train=None, disturb=False):
    rt=RUARuntime(RUAConfig(),physics="mujoco")
    rt.env.lift_thresholds=dict(policy)
    if x:
        rt.inject_disturbance("move_object",dict(obj_id="blue_cube",x=x,y=.145))
    rt.mission.start(rt,PROGRAM)
    moved=False
    start=time.perf_counter()
    for i in range(700):
        rt.step_once()
        if disturb and not moved and rt.env.held_object_id=="blue_cube" and rt.env.ee_pos[2]>.13:
            rt.inject_disturbance("force_slip",{})
            moved=True
        if rt.mission.status!="running":
            break
    elapsed=time.perf_counter()-start
    data=json.loads(json.dumps(rt.episode.export(),allow_nan=False))
    if train is not None:
        audit=train.ingest(data)
    else:
        audit=replay(data)
    events=data["events"]
    steps=[e for e in events if e["kind"]=="step"]
    peaks=[max(e["scene"]["contacts"].values(),default=0.) for e in steps]
    result=dict(scene=str(x)+("-slip" if disturb else ""),ticks=len(steps),
                mean_tick_ms=round(1000*elapsed/len(steps),3),peak_n=max(peaks),
                recoveries=sum(e["kind"]=="recovery" for e in events),
                false_successes=audit["metrics"]["false_successes"],status=rt.mission.status,
                stable=bool(audit.get("missions") and audit["missions"][-1]["stable"] and rt.mission.status=="succeeded"),
                skill_checks=[(r["skill"],r["audit"],r["post"].count("PASS")) for r in audit["results"]])
    print(result,flush=True)
    return result


def run(out, base=None):
    out.mkdir(parents=True,exist_ok=False)
    bank=LiftBank.load(base) if base else LiftBank()
    training=[]
    if not base:
        training=[trial(x,{},train=bank) for x in (0,-.09)]
        training.append(trial(-.065,{},train=bank,disturb=True))
    bank.save(out/"bank.json")
    policy=LiftBank.load(out/"bank.json").thresholds()
    print("Thresholds",policy,flush=True)
    old,new=[],[]
    for x in (-.115,-.035):
        old.append(trial(x,{}))
        new.append(trial(x,policy))
    if any("REGRASP_AFTER_SLIP" in row["failures"] for row in bank.rows.values()):
        # A recorded slip adds a new fault-injection case at a different position.
        old.append(trial(-.085,{},disturb=True))
        new.append(trial(-.085,policy,disturb=True))
    report=dict(train=training,thresholds=policy,baseline=old,candidate=new,decision=compare(old,new))
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if not policy or not all(r["stable"] and not r["false_successes"] for r in old+new):
        raise RuntimeError("Check report")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--bank",type=Path)
    args=parser.parse_args()
    run(args.out,args.bank)
