"""Paired scene checks with frozen model evidence and independent simulation replay."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.foundation_task import run, DATA
from rua.episode import replay


def evaluate(args):
    evidence,expected,fault,pixel = args
    r = run(evidence["seed"],evidence["prompt"],fault,evidence,pixel=pixel)
    trace = json.loads(json.dumps(r["episode"],allow_nan=False))
    review = replay(trace)["visual"]
    action = r["plan"][0]["action"]
    curves = [e for e in r["plan"] if e["task"]=="spline"]
    direct = [e for e in r["plan"] if e["task"]=="attention" and e["accepted"]]
    want = fault!="blind"
    if (bool(direct)!=pixel or r["success"]!=want or r["settled"]!=want or review["verified"]!=want
            or review["settled"]!=want or r["motion_authorized"] or r["clearance"]<.045
            or bool(curves)!=(fault=="obstacle") or 2*action["index"]+action["site"]!=expected
            or (not want and (r["reason"]!="vision_lost" or r["steps"]!=8))):
        raise ValueError((evidence["seed"],fault,r["reason"]))
    row = dict(review=review,splines=len(curves),pose=r["plan"][0]["pose"],
               **{k:r[k] for k in ("seed","fault","steps","reason","settled","success","clearance","motion_authorized")})
    if pixel:
        row.update(attention_steps=len(direct),fallback=r["fallback"])
    print(row["seed"],fault,row["reason"],flush=True)
    return row


if __name__=="__main__":
    scenes = json.loads(Path(sys.argv[1]).read_text())
    trained = json.loads((DATA/"policy.json").read_text())
    seeds = {e["seed"] for e in scenes}
    if len(scenes)!=4 or len(seeds)!=4 or seeds.intersection(trained["seeds"]):
        raise ValueError("expected four distinct held-out scenes")
    labels = [3,0,3,0] if "--transfer" in sys.argv else [1,2,1,2]
    jobs = [(e,i,f,"--baseline" not in sys.argv) for e,i in zip(scenes,labels) for f in ("blind",None,"obstacle")]
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(evaluate,jobs))
    with open(sys.argv[2],"x") as out:
        json.dump(rows,out,indent=2,allow_nan=False)
