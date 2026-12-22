"""Predeclared tilted tabletop cases. Re-run every policy action during review."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.transfer_task import TransferSession
from rua.episode import replay
from rua.unified_vla import DATA
from hashlib import sha256

CN = "把红色放到右区；检查绿色；把蓝色放到左区"
EN = "Inspect blue + Inspect green; Move red to the left bin"
CASES = [
    (921,CN,"miss","bars",{},"verified"),
    (922,CN,"slip","bars",{},"verified"),
    (923,EN,None,"clear",{},"verified"),
    (924,"检查红色；检查蓝色",None,"transient",{"red":[8,-7,150],"blue":[-6,8,-155]},"verified"),
    (925,CN,None,"opaque",{},"insufficient_views"),
    (926,CN,"blind","bars",{},"vision_lost"),
    (927,CN,"jam","bars",{},"retry_exhausted"),
    (928,"把红色放到左区；把绿色放到左区+把红色放到右区",None,"bars",{},"verified"),
    (929,"检查蓝色+检查红色+检查绿色；把红色放到左区+把蓝色放到右区","miss","bars",{},"verified"),
    (930,"Inspect green; Move blue to the near right bin",None,"bars",{"green":[-9,8,177]},"verified"),
]


def trial(case):
    torch.set_num_threads(1)
    seed,text,fault,visibility,poses,expected = case
    s = TransferSession(seed,text,fault,poses,visibility)
    r = s.run()
    trace = json.loads(json.dumps(r["episode"],allow_nan=False))
    audit = replay(trace)["visual"]
    passed = (expected==r["reason"] and r["steps"]==r["proposals"]
              and not r["motion_authorized"] and audit["verified"]==r["success"]
              and audit["accepted"]==r["accepted"] and audit["completed"]==r["completed"]
              and (expected!="verified" or (audit["settled"] and s.finished==len(s.tasks) and r["accepted"]>0))
              and (fault not in ("miss","slip") or s.retries==1)
              and (visibility!="transient" or any(e["task"]=="change_view" for e in s.log)))
    print(seed,r["reason"],s.finished,r["steps"],r["accepted"],passed,flush=True)
    return dict(seed=seed,prompt=text,visibility=visibility,poses=poses,fault=fault,expected=expected,
                review=audit,passed=passed,**{k:r[k] for k in ("success","reason","completed","steps",
                                                          "proposals","accepted","plan")})


if __name__=="__main__":
    model = sha256((DATA/"shared.npz").read_bytes()).hexdigest()
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(trial,CASES))
    if model!=sha256((DATA/"shared.npz").read_bytes()).hexdigest():
        raise ValueError("checkpoint changed during evaluation")
    Path(sys.argv[1]).write_text(json.dumps(dict(model=model,rows=rows),indent=2,ensure_ascii=False))
    if not all(r["passed"] for r in rows):
        sys.exit(1)
