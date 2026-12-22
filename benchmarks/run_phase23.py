"""Frozen scenarios including reference grounding, scene changes and refusal to move."""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.aligned_task import AlignedSession
from rua.episode import replay
from rua.aligned_vla import DATA

CN = "把红色放到右区；检查绿色；把蓝色放到左区"
CASES = [
 (1021,CN,"miss","bars",{},"verified"),
 (1022,"检查蓝色；把红色放到右区","slip","bars",{},"verified"),
 (1023,"Examine the leftmost piece; deliver green to the right bin","turn","bars",{},"verified"),
 (1024,"查验中间的物体；转运最右侧物体到左区","turn","transient",{},"verified"),
 (1025,"Inspect red + Inspect blue; carry green to the left bin",None,"clear",{"green":[7,-6,163]},"verified"),
 (1026,CN,"jam","bars",{},"retry_exhausted"),
 (1027,CN,"blind","bars",{},"vision_lost"),
 (1028,CN,None,"opaque",{},"insufficient_views"),
 (1029,"把红色放到左区；把绿色放到左区+把红色放到右区",None,"bars",{},"verified"),
 (1030,"检查红色+检查绿色+检查蓝色；把红色放到左区+把蓝色放到右区","turn","bars",{},"verified"),
 (1031,"将最左侧物件安置到右区；检视最左侧物件",None,"bars",{},"verified"),
 (1032,"检查蓝色；把绿色放到右区",None,"bars",{"blue":[-8,7,-155]},"verified"),
]


def run(case):
    torch.set_num_threads(1)
    seed,text,fault,visibility,poses,expect = case
    s = AlignedSession(seed,text,fault,poses,visibility)
    r = s.run()
    trace = json.loads(json.dumps(r["episode"],allow_nan=False))
    check = replay(trace)["visual"]
    passed = (r["reason"]==expect and not r["motion_authorized"] and r["proposals"]==r["steps"]
              and check["verified"]==r["success"] and check["completed"]==r["completed"]
              and (expect!="verified" or (check["settled"] and s.finished==len(s.tasks)
                                         and r["accepted"]>0 and r["wrist_steps"]>0))
              and (fault!="turn" or r["reoriented"]>=1)
              and (fault not in ("miss","slip") or check["retries"]==1))
    if seed in (1023,1024,1031):
        chosen = [p["color"] for p in s.log if p["task"]=="checkpoint"]
        colors = ["red","blue","green"]
        want = {1023:[colors[seed%3],"green"],1024:[colors[(seed+2)%3],colors[(seed+1)%3]],
                1031:[colors[seed%3],colors[(seed+2)%3]]}
        passed = passed and chosen==want[seed]
    print(seed,r["reason"],r["steps"],s.finished,r["reoriented"],r["wrist_steps"],passed,flush=True)
    return dict(seed=seed,prompt=text,fault=fault,occlusion=visibility,poses=poses,
                expected=expect,passed=passed,review=check,
                **{k:r[k] for k in ("steps","success","reason","completed","accepted",
                                      "wrist_steps","reoriented","checkpoint","plan")})


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(run,CASES))
    Path(sys.argv[1]).write_text(json.dumps(rows,indent=2,ensure_ascii=False))
    if not all(r["passed"] for r in rows):
        sys.exit(1)
