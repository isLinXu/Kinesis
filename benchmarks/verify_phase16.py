"""Validate skill lineage, recognition, complete transfer trials and browser replay."""
import argparse
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.train_phase16 import fit
from rua.vla_policy import DATA,ALIASES,COLORS,choose
from rua.vla_geometry import reachable
from rua.vla_learning import selected
from rua.episode import replay


def language():
    count = 0
    for a,b in itertools.permutations(COLORS,2):
        rows = [dict(color=a,xy=[-.18,.12]),dict(color=b,xy=[.19,.10])]
        for i,c in enumerate((a,b)):
            cn,en = ALIASES[list(COLORS).index(c)]
            ref = ("左","右")[i]
            for j,dest in enumerate(("左","右")):
                zone = ("A","B")[j]
                english = ("left","right")[j]
                position = ("leftmost","rightmost")[i]
                prompts = [f"劳驾，把{cn}的那根搬到{dest}手边去吧",f"{cn}色那件可以帮忙挪去{zone}区吗",
                           f"请把{ref}边那根放到{dest}边",f"Could you carry the {en} piece to the {english} please?",
                           f"Send the {position} bar to bin {zone}"]
                for text in prompts:
                    result = choose(text,rows)
                    if result["index"]!=i or result["site"]!=j:
                        raise ValueError(text)
                    count += 1
    return count


def verify(history,rows,ep):
    skill = selected(history)
    train = {r["seed"] for r in history["failures"]+history["pairs"]}
    seeds = {r["seed"] for r in rows}
    if train & seeds or len(seeds)!=4 or ep["visual_seed"] in train|seeds:
        raise ValueError("invalid evaluation split")
    for seed in seeds:
        group = [r for r in rows if r["seed"]==seed]
        if len(group)!=5 or {r["fault"] for r in group}!={None,"blind","combined","shift","obstacle"}:
            raise ValueError("incomplete fault coverage")
        for r in group:
            ok = r["fault"]!="blind"
            if (r["skill"]!=skill or r["motion_authorized"] is not False
                    or any(r[k] is not ok for k in ("success","verified","settled"))
                    or r["reason"]!=("verified" if ok else "vision_lost")
                    or not 0<r["steps"]<=360 or r["clearance"]<.045
                    or r["detour"]!=(r["fault"] in ("combined","obstacle"))
                    or r["relocks"]!=int(r["fault"] in ("combined","shift"))):
                raise ValueError(f"failed transfer {seed} {r['fault']}")
            reachable(r["plan"][0]["pose"])
    if (ep["physics_version"]!=11 or not replay(ep)["visual"]["verified"]
            or ep["events"][-1]["policy"]!=skill):
        raise ValueError("invalid UI evidence")
    return dict(simulation_only=True,language_cases=language(),transfer_trials=len(rows),
                verified=sum(r["verified"] for r in rows),blind_stops=sum(not r["success"] for r in rows),
                detours=sum(r["detour"] for r in rows),relocks=sum(r["relocks"] for r in rows),
                minimum_tcp_clearance_m=min(r["clearance"] for r in rows),ui_steps=ep["ticks"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,nargs="?",default=DATA)
    directory = p.parse_args().directory
    def load(name):
        return json.loads((directory/(name+".json")).read_text())
    if load("weights")!=fit() or load("weights")!=json.loads((DATA/"weights.json").read_text()):
        raise ValueError("weight mismatch")
    print(json.dumps(verify(load("skill"),load("holdout"),load("ui/visual")),indent=2))
