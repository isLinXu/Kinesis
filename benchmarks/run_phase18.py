"""Frozen task grid. Preserve failures and independent body checks in the denominator."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.multitask_task import run
from rua.multitask import prompt, TASKS, SITES, COLORS
from rua.visual_pick import Blocked
from rua.episode import replay


def fresh():
    for i in range(10):
        yield 195000+7*i,i%4,i%5,"obstacle" if i>=5 else None


def transfer():
    # Hold target position fixed for each paired fault, vary target color independently.
    for i in range(10):
        yield 196000+4*i+(i//2)%4,(i%5)%4,i%5,None if i<5 else "obstacle"


def grid():
    for i in range(20):
        seed = 193000+4*i+i%4
        idx = [0,1,2,3][i//5]
        yield seed,idx,i%5,"obstacle" if i%2 else None
    for i in range(4):
        yield 194000+i,i,i,"blind"


def trial(case):
    seed,idx,task,fault,side,timed = case
    text = prompt((seed+idx)%4,task,(seed//4)%2)
    text = text.replace("Move","Bring").replace("请把","帮我把").replace("放到","送去")
    row = dict(seed=seed,object=idx,task=TASKS[task],fault=fault,prompt=text)
    try:
        r = run(seed,text,fault,side=side,timed=timed)
    except (Blocked,ValueError) as exc:
        return dict(**row,reason=str(exc),success=False,steps=0,review=False)
    ep = json.loads(json.dumps(r["episode"],allow_nan=False))
    check = replay(ep)["visual"]
    action = r["plan"][0]["action"]
    if (check["verified"]!=r["success"] or check["settled"]!=r["settled"]
            or action["task"]!=TASKS[task] or action["color"]!=COLORS[(seed+idx)%4]
            or r["motion_authorized"]):
        raise ValueError("audit or grounding mismatch")
    steps = [e for e in ep["events"] if e["kind"]=="step"]
    if r["success"]:
        final = steps[-1]["state"]
        dest = steps[0]["state"]["objects"][f"body_{idx}"] if task==4 else [*SITES[task],.03]
        if (not r["lifted"] or not r["settled"] or r["clearance"]<.045 or final["held"]
                or math.dist(final["objects"][f"body_{idx}"],dest)>.022
                or len(set(e["phase"] for e in steps))!=10):
            raise ValueError("false success")
    compact = [[e["phase"],e["state"]["ee"],[e["command"][k] for k in ("dx","dy","dz","gripper_cmd")],
                e["state"]["held"]] for e in steps]
    print(seed,idx,text,r["family"],fault,r["reason"],r["steps"],flush=True)
    return dict(**row,review=True,trajectory=compact,**{k:r[k] for k in
        ("family","success","reason","steps","lifted","settled","clearance")})


def summary(rows):
    result = {}
    for key in ("task","family","fault"):
        result[key] = {}
        for val in sorted({str(r.get(key,"unresolved")) for r in rows}):
            group = [r for r in rows if str(r.get(key,"unresolved"))==val]
            result[key][val] = [sum(r["success"] for r in group),len(group)]
    total = sum(r["fault"]!="blind" for r in rows)
    n = sum(r["success"] for r in rows if r["fault"]!="blind")
    result.update(successes=n,trials=total,reviewed=sum(r["review"] for r in rows),
                  blind_stops=sum(r["fault"]=="blind" and r["reason"]=="vision_lost" and r["steps"]==8 for r in rows))
    return result


if __name__=="__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(5) as pool:
        rows = []
        with (out/"traces.jsonl").open("x") as f:
            cases = fresh() if "--fresh" in sys.argv else grid()
            if "--transfer" in sys.argv:
                cases = transfer()
            if "--windows" in sys.argv:
                cases = (c for c in [*grid(),*fresh()] if c[2]==4 and c[3]=="obstacle")
            if "--transfer-window" in sys.argv:
                cases = (c for c in transfer() if c[2]==4 and c[3]=="obstacle")
            for row in pool.map(trial,((*case,"--baseline" not in sys.argv,"--untimed" not in sys.argv) for case in cases)):
                f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
                f.flush()
                row.pop("trajectory",None)
                rows.append(row)
    (out/"report.json").write_text(json.dumps(dict(metrics=summary(rows),rows=rows),ensure_ascii=False,indent=2))
    print(summary(rows))
