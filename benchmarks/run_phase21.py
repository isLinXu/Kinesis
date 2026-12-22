"""Closed-loop volume manipulation and deterministic replay. Never loads hardware."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.volume_task import VolumeSession
from rua.episode import replay

CN = "把红色放到右区；检查绿色；把蓝色放到左区"
EN = "Inspect blue + Inspect green; Move red to the left bin"
BAR = ["00111100"]*10
END = ["01111110"]*2+["00000000"]*6+["01111110"]*2
CUSTOM = {"red":[BAR]*3+[["01111110"]*2+["00111100"]*6+["01111110"]*2]*3+[END]*2}
CASES = [
    (831,CN,"miss","bars",None,"verified"),
    (832,CN,None,"clear",None,"verified"),
    (833,EN,"slip","bars",None,"verified"),
    (834,CN,"jam","bars",None,"retry_exhausted"),
    (835,CN,None,"opaque",None,"insufficient_views"),
    (836,CN,"blind","bars",None,"vision_lost"),
    (837,"检查红色；把红色放到左区",None,"bars",CUSTOM,"verified"),
    (838,"把红色放到左区；把绿色放到左区+把红色放到右区",None,"bars",None,"verified"),
    (839,"检查红色+检查绿色+检查蓝色；检查绿色；把蓝色放到左区+把红色放到右区","miss","bars",None,"verified"),
    (840,"检查绿色；把蓝色送到右近区；把红色放到左近区",None,"bars",None,"verified"),
]


def trial(case):
    import torch
    torch.set_num_threads(1)
    seed,text,fault,mode,masks,expected = case
    s = VolumeSession(seed,text,fault,masks,mode)
    r = s.run()
    check = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    passed = (r["reason"]==expected and r["steps"]==s.actor.calls and not r["motion_authorized"]
              and r["success"]==check["verified"] and check["completed"]==r["completed"]
              and (expected!="verified" or (check["settled"] and s.finished==len(s.tasks)))
              and (fault not in ("miss","slip") or s.retries==1))
    print(seed,r["reason"],s.finished,s.retries,r["steps"],passed,flush=True)
    return dict(seed=seed,prompt=text,occlusion=mode,custom=bool(masks),fault=fault,expected=expected,
                passed=passed,review=check,network_calls=s.actor.calls,
                first_view=s.views[0] if s.views else None,
                **{k:r[k] for k in ("completed","success","reason","steps","plan")})


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(trial,CASES))
    with Path(sys.argv[1]).open("x") as f:
        json.dump(rows,f,indent=2,ensure_ascii=False)
    if not all(r["passed"] for r in rows):
        sys.exit(1)
