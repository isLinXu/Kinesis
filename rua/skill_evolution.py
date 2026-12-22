"""Bounded generation and promotion of visual feedback schedules."""
from .semantic_task import validate


def mutate(parent):
    # Add the next observation at a 160 ms control cadence.
    return validate(parent+[(parent[-1] if parent else 0)+4])


def decide(parent,candidate,rows):
    if candidate!=mutate(parent):
        raise ValueError("not a supported mutation")
    pairs = {}
    for r in rows:
        if r["schedule"] not in (parent,candidate) or r["motion_authorized"] is not False:
            raise ValueError("wrong trial")
        group = pairs.setdefault((r["seed"],r["fault"],r["prompt"]),{})
        key = r["schedule"]==candidate
        if key in group or r["verified"]!=r["success"] or r["settled"]!=r["success"]:
            raise ValueError("duplicate or inconsistent result")
        group[key] = r
    if len({k[0] for k in pairs})<2 or any(len(g)!=2 for g in pairs.values()):
        raise ValueError("incomplete pairs")
    wins = 0
    for (_,fault,_),group in pairs.items():
        old,new = group[False],group[True]
        if not new["verified"] or new["steps"]>old["steps"]*1.2 and old["verified"]:
            return parent
        if new["corrections"] < old["corrections"]:
            return parent
        wins += int(not old["verified"] or new["corrections"]>old["corrections"])
    return candidate if wins>=2 else parent


def promoted(data):
    """Re-evaluate every generation before loading a local candidate."""
    parent = []
    trials = data["evidence"]
    seeds = {r["seed"] for r in trials}
    for index,step in enumerate(data["history"]):
        child = mutate(parent)
        faults = [None,"early"] if index==0 else [None,"early","late","twice"]
        rows = [r for r in trials if r["schedule"] in (parent,child) and r["fault"] in faults]
        if (step["parent"]!=parent or step["candidate"]!=child or step["faults"]!=faults or
                any({r["fault"] for r in rows if r["seed"]==seed}!=set(faults) for seed in seeds)):
            raise ValueError("incomplete generation")
        selected = decide(parent,child,rows)
        if selected!=step["selected"]:
            raise ValueError("promotion mismatch")
        parent = selected
    if not parent or parent!=data["schedule"]:
        raise ValueError("unvalidated schedule")
    return parent
