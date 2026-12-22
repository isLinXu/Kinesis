"""Independent scene oracle. Reference identities never enter the controller."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_phase24 import geometry,init,poses
from benchmarks.collect_phase21 import digest
from rua.multitask import COLORS
from rua.episode import replay
from rua.shift_task import ShiftSession,ShiftWorld

PLAN = Path(__file__).with_name("plan25.json")
SPEC = json.loads(PLAN.read_text())


def scene(seed):
    return geometry(seed,ShiftWorld)


def run(seed,spec=SPEC,session=ShiftSession):
    i = seed-spec["operations"][0]
    fault = spec["faults"][(i+i//8)%8]
    mode = "opaque" if fault=="opaque" else "transient" if i%3==0 else "bars"
    prompt = ("查验中间物件；将最左侧物件转运到右区" if i%2 else
              "Review the middle object; carry the leftmost piece to the right bin")
    s = session(seed,prompt,None if fault=="opaque" else fault,poses(seed),mode)
    order = sorted((obj.pos[0],COLORS[(j+seed)%3]) for j,obj in enumerate(s.env.objects.values()))
    expected = [order[1][1],order[0][1]]
    r = s.run()
    audit = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    goal = dict(blind="vision_lost",opaque="insufficient_views",jam="retry_exhausted").get(fault,"verified")
    chosen = [v["color"] for v in r["plan"] if v["task"]=="checkpoint"]
    passed = (not r["motion_authorized"] and r["reason"]==goal and audit["verified"]==r["success"]==(goal=="verified")
              and (not r["success"] or (chosen==expected and audit["settled"]))
              and (fault not in ("combo","reacquire") or audit["resurveys"]>=2)
              and (fault not in ("combo","turn") or audit["reoriented"]>=1)
              and (fault not in ("combo","slip","miss") or audit["retries"]==1))
    print(seed,fault,r["reason"],passed,flush=True)
    return dict(seed=seed,fault=fault,mode=mode,prompt=prompt,expected=expected,chosen=chosen,
                review=audit,passed=passed,**{k:r[k] for k in ("reason","success","steps","plan","checkpoint")})


def evaluate(out):
    with ProcessPoolExecutor(6,initializer=init) as pool:
        for key,func in (("operations",run),("scenes",scene)):
            rows = list(pool.map(func,range(*SPEC[key])))
            report = dict(protocol=digest(PLAN),rows=rows)
            if key=="scenes":
                values = [o for r in rows for o in r["objects"]]
                report.update(measured=len(values),accepted=sum(o["accepted"] for o in values),
                              metrics={k:np.percentile([o[k] for o in values],[50,95,100]).tolist()
                                       for k in ("center_mm","jaw_deg","normal_deg")})
            else:
                report.update(passed=sum(r["passed"] for r in rows),successes=sum(r["success"] for r in rows))
            (out/(key+".json")).write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
