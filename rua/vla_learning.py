"""Generate a detour from blocked trajectories and gate it on new paired trials."""
from .vla_task import BASE,validate


def propose(failures):
    heights = []
    for row in failures:
        if (row["reason"] not in ("route_blocked","stale_target") or row["success"] or row["settled"]
                or row["verified"] or row["skill"]!=BASE or row["motion_authorized"]):
            raise ValueError("expected a blocked simulation")
        evidence = row["failure"]
        if row["reason"]=="stale_target":
            if not evidence or evidence["phase"]!="approach" or evidence["tick"]<=12:
                raise ValueError("missing stale target evidence")
            continue
        if not evidence or evidence["phase"]!="carry" or not evidence["obstacle"]:
            raise ValueError("missing obstacle evidence")
        heights.append(evidence["obstacle"][2]+.23)
    if not failures:
        raise ValueError("no failed trajectory")
    if not heights:
        return validate(dict(period=BASE["period"]//2,overpass=0.))
    height = next((z for z in (.34,.38) if z>=max(heights)),None)
    if height is None:
        raise ValueError("no bounded recovery")
    return validate(dict(period=BASE["period"]//2,overpass=height))


def gate(failures,rows):
    candidate = propose(failures)
    sources = {r["seed"] for r in failures}
    pairs = {}
    for r in rows:
        if (r["seed"] in sources or r["motion_authorized"] or r["success"]!=r["verified"]
                or r["success"]!=r["settled"] or r["skill"] not in (BASE,candidate)):
            raise ValueError("unverified transfer")
        key = (r["seed"],r["prompt"],r["fault"])
        arm = r["skill"]==candidate
        pair = pairs.setdefault(key,{})
        if arm in pair:
            raise ValueError("duplicate trial")
        pair[arm] = r
    seeds = {k[0] for k in pairs}
    if len(seeds)<2 or any({k[2] for k in pairs if k[0]==seed}!={None,"combined"} for seed in seeds):
        raise ValueError("missing task coverage")
    wins = 0
    for key,pair in pairs.items():
        if len(pair)!=2:
            raise ValueError("missing comparison")
        old,new = pair[False],pair[True]
        if not new["success"] or new["clearance"]<.045 or (old["success"] and new["steps"]>1.25*old["steps"]):
            return BASE
        if key[2]=="combined" and new["detour"] and not old["success"]:
            wins += 1
    return candidate if wins>=2 else BASE


def selected(data):
    skill = gate(data["failures"],data["pairs"])
    if data["selected"]!=skill:
        raise ValueError("promotion mismatch")
    return skill
