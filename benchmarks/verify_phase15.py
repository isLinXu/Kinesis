"""Recheck policy selection, task evidence, splits and browser episode."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.semantic_task import POLICY
from rua.skill_evolution import promoted
from rua.episode import replay


def verify(policy,rows,episode):
    schedule = promoted(policy)
    train = {r["seed"] for r in policy["evidence"]}
    seeds = {r["seed"] for r in rows}
    if len(seeds)<4 or train & seeds or episode["visual_seed"] in seeds|train:
        raise ValueError("invalid split")
    expected = {None:0,"early":1,"late":1,"twice":2,"blind":0}
    for seed in seeds:
        group = [r for r in rows if r["seed"]==seed]
        if (len(group)!=len(expected) or {r["fault"] for r in group}!=set(expected)
                or len({r["prompt"] for r in group})!=1):
            raise ValueError("incomplete fault coverage")
    if len({r["prompt"] for r in rows})<4:
        raise ValueError("missing linguistic variation")
    for r in rows:
        ok = r["fault"]!="blind"
        plan = r["plan"]
        if (any(r[k] is not ok for k in ("success","verified","settled"))
                or r["motion_authorized"] is not False or r["schedule"]!=schedule
                or r["reason"]!=("verified" if ok else "vision_lost")
                or not 0<r["steps"]<=850 or len(plan)!=(3 if ok else 2)
                or plan[0]["support"]["contacts"]!=2 or not plan[0]["support"]["stable"]
                or r["corrections"]!=expected[r["fault"]]
                or sum(c["corrected"] for c in plan[1]["checks"])!=r["corrections"]):
            raise ValueError("invalid task evidence")
    if (episode["physics_version"]!=10 or episode["events"][-1]["schedule"]!=schedule
            or not replay(episode)["visual"]["verified"]):
        raise ValueError("invalid browser replay")
    return dict(schedule=schedule,training_trials=len(policy["evidence"]),generations=len(policy["history"]),
                verified=sum(r["verified"] for r in rows),blind_stops=sum(not r["success"] for r in rows),
                corrected_trials=sum(bool(r["corrections"]) for r in rows),
                corrections=sum(r["corrections"] for r in rows),ui_ticks=episode["ticks"],simulation_only=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path,nargs="?",default=POLICY.parent)
    d = parser.parse_args().directory
    print(json.dumps(verify(*(json.loads((d/name).read_text()) for name in
                              ("policy.json","holdout.json","ui/visual.json"))),indent=2))
