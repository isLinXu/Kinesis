"""Compact verified MuJoCo trajectories. No environment state is loaded by the learner."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.run_phase16 import trial, BASE
from rua.episode import replay


def collect(job):
    seed,prompt,fault,policy = job
    r = trial(seed,fault,policy,prompt)
    ep = json.loads(json.dumps(r["episode"],allow_nan=False))
    audit = replay(ep)["visual"]
    if (audit["verified"]!=r["success"] or audit["settled"]!=r["settled"]
            or r["motion_authorized"] or r["success"]!=r["settled"]):
        raise ValueError("unverified trial")
    rows = []
    for e in ep["events"]:
        if e["kind"]!="step":
            continue
        c = e["command"]
        rows.append([e["phase"],e["target"],e["state"]["ee"],[c[k] for k in ("dx","dy","dz","gripper_cmd")]])
    return dict(seed=seed,prompt=prompt,fault=fault,success=r["success"],reason=r["reason"],
                skill=r["skill"],plan=r["plan"],steps=rows,views=[(f["tick"],f["obstacle"]) for f in r["views"]])


if __name__=="__main__":
    jobs = [(seed,prompt,f,p) for seed,prompt in [(160005,"请帮我把蓝色条块放去右侧"),
             (160007,"move the red piece to the left")] for f in (None,"combined") for p in (BASE,None)]
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(collect,jobs))
    with Path(sys.argv[1]).open("x") as out:
        json.dump(data,out,allow_nan=False,separators=(",",":"))
