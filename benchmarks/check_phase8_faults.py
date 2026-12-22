"""Replay the known occlusion failures and intentional negatives without changing the training bank."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_pick import run_scene
from rua.episode import replay


def check():
    baseline=json.loads((ROOT/"benchmarks/results/phase8/occlusion_before.json").read_text())
    failing = [r for split in ("validation","confirmation") for r in baseline[split]["rows"]
               if r["arm"]=="frozen" and not r["success"]]
    cases = [(r["seed"],r["selection"],r["fault"],"verified") for r in failing]
    cases.extend((0,0,fault,reason) for fault,reason in [
        ("hide","missing_instance"),("jump","moved_too_far"),
        ("slip","lost_grip"),("blind_end","placement_unverified")])
    rows=[]
    for seed,selection,fault,expected in cases:
        r,_=run_scene(seed,selection,fault=fault,runtime=True)
        r.pop("after")
        r["audit"]=replay(json.loads(json.dumps(r.pop("episode"),allow_nan=False)))["visual"]
        if r["reason"]!=expected or r["success"]!=(expected=="verified") or r["audit"]["verified"]!=r["success"]:
            raise RuntimeError((seed,r["reason"]))
        rows.append(r)
        print(seed,fault,r["reason"],r["audit"],flush=True)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    results=check()
    with parser.parse_args().output.open("x") as out:
        json.dump(results,out,indent=2,allow_nan=False)
