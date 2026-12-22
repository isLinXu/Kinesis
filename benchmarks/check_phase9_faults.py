"""Negative controls and reproduction of partial-occlusion cases in runtime."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.episode import replay
from rua.transition_bank import TransitionBank
from rua.visual_pick import run_scene


def check():
    weights = TransitionBank.load(ROOT/"benchmarks/results/phase8/bank.json").weights()
    cases = [(0,None,"verified"),(3,None,"verified"),(1,"late_shift","verified"),
             (0,"neighbor","neighbor_changed"),(2,"hide","missing_instance"),
             (3,"jump","moved_too_far"),(1,"slip","lost_grip"),
             (2,"blind_end","placement_unverified")]
    rows = []
    for seed,fault,reason in cases:
        r,_ = run_scene(seed,seed,clutter=True,mode="mpc",weights=weights,runtime=True,fault=fault)
        audit = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
        print(seed,fault,r["reason"],audit,flush=True)
        if r["reason"]!=reason or audit["verified"]!=(reason=="verified") or (r["success"] and not audit["settled"]):
            raise RuntimeError("Unexpected fault outcome")
        rows.append(dict(seed=seed,selection=seed,fault=fault,reason=reason,steps=r["steps"],audit=audit))
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    dest = parser.parse_args().output
    rows = check()
    with dest.open("x") as f:
        json.dump(rows,f,indent=2)
