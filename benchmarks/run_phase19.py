"""Predefined closed-loop cases, including stops and a held-out asymmetric shape."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.interaction import neural_session
from rua.interaction_data import DATA
from rua.episode import replay

CN = "把红色放到右区；检查绿色；把蓝色放到左区"
EN = "Inspect the blue piece; bring red to the left bin; put green in the right bin"
CASES = [(212000,CN,None),(212001,EN,"miss"),(212002,CN,"slip"),
         (212003,EN,"jam"),(212004,CN,"blind"),(213000,EN,None),
         (213001,CN,"miss"),(213002,CN+"；检查红色",None),
         (213003,EN+"; inspect red; inspect green","slip"),
         (213004,"检查绿色；把蓝色送去右近区；把红色放到左近区",None)]


def trial(args):
    import torch
    torch.set_num_threads(1)
    seed,text,fault = args
    s = neural_session(seed,text,fault)
    r = s.run()
    ep = json.loads(json.dumps(r["episode"],allow_nan=False))
    check = replay(ep)["visual"]
    if check["verified"]!=r["success"] or r["motion_authorized"]:
        raise ValueError("audit mismatch")
    expected = {"blind":"vision_lost","jam":"retry_exhausted"}.get(fault,"verified")
    passes = (r["reason"]==expected and (expected!="verified" or
              (r["completed"]==len(s.tasks) and check["settled"])) and
              (fault not in ("miss","slip") or s.retries==1) and s.actor.calls==r["steps"])
    print(seed,fault,r["reason"],r["completed"],r["steps"],s.retries,passes,flush=True)
    return dict(seed=seed,program=text,fault=fault,expected=expected,passed=passes,review=check,
                novel=seed>=213000,network_calls=s.actor.calls,
                **{k:r[k] for k in ("steps","completed","reason","success","plan")})


if __name__=="__main__":
    seeds = {e["seed"] for e in json.loads((DATA/"corpus/manifest.json").read_text())["episodes"]}
    assert not seeds.intersection(c[0] for c in CASES)
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(trial,CASES))
    with open(sys.argv[1],"x") as out:
        json.dump(rows,out,indent=2,ensure_ascii=False)
    if not all(r["passed"] for r in rows):
        sys.exit(1)
