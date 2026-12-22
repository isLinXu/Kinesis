"""Out-of-training scene suite. Keep every seed and replay every operation."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.detail_task import ChallengeWorld,DetailSession,FAMILIES
from rua.episode import replay
from rua.pose_world import reconstruct
from rua.multitask import COLORS
from rua.surface_policy import SurfaceCheck,check_angles
from rua.visual_pick import Blocked

PLAN = Path(__file__).with_name("design24.json")
SPEC = json.loads(PLAN.read_text())


def poses(seed):
    rng = np.random.default_rng(seed)
    return {c:rng.uniform([-12,-12,-180],[12,12,180]).tolist() for c in COLORS[:3]}


def geometry(seed,world_type=ChallengeWorld):
    env = world_type(seed,poses(seed))
    mode = "bars" if seed%3 else "clear"
    try:
        try:
            rows,xyz,_ = reconstruct(env,mode)
        except Blocked:
            rows,xyz,_ = reconstruct(env,mode,True)
        result = []
        for i,obj in enumerate(env.objects.values()):
            color = COLORS[(seed+i)%3]
            pose = rows[color]["pose"]
            raw = surface.predict(xyz[color])
            basis = Rotation.from_euler("xyz",env.poses[color],degrees=True).as_matrix()
            truth = np.column_stack((basis[:,1],basis[:,0],-basis[:,2]))
            gap = check_angles(raw,np.asarray(pose["rotation"]))
            observed = check_angles(raw,truth)
            result.append(dict(color=color,family=obj.family,**observed,
                center_mm=float(np.linalg.norm(np.subtract(obj.pos,pose["center"]))*1000),
                accepted=gap["jaw_deg"]<=18 and gap["normal_deg"]<=12))
        return dict(seed=seed,mode=mode,objects=result)
    except Blocked as exc:
        return dict(seed=seed,mode=mode,objects=[],reason=str(exc))


def operation(seed):
    i = seed-SPEC["operations"][0]
    case = SPEC["faults"][(i+i//8)%8]
    fault = None if case=="opaque" else case
    mode = "opaque" if case=="opaque" else "transient" if i%3==0 else "bars"
    prompt = ("Review the middle object; carry the leftmost piece to the right bin"
              if (i//4)%2 else "检视中间物件；将最左侧物件转运到右区")
    s = DetailSession(seed,prompt,fault,poses(seed),mode)
    r = s.run()
    audit = replay(json.loads(json.dumps(r["episode"],allow_nan=False)))["visual"]
    expect = dict(opaque="insufficient_views",jam="retry_exhausted",blind="vision_lost").get(case,"verified")
    actual = [e["color"] for e in r["plan"] if e["task"]=="checkpoint"]
    want = [COLORS[(seed+2)%3],COLORS[seed%3]]
    passed = (not r["motion_authorized"] and r["reason"]==expect and r["success"]==(expect=="verified")
              and audit["verified"]==r["success"] and audit["completed"]==r["completed"]
              and (not r["success"] or (audit["settled"] and actual==want and r["checks"]>=4))
              and (case not in ("turn","combo") or r["reoriented"]>0)
              and (case not in ("combo","reacquire") or r["resurveys"]>0)
              and (case not in ("combo","miss","slip") or audit["retries"]==1))
    print(seed,case,r["reason"],passed,flush=True)
    return dict(seed=seed,case=case,mode=mode,prompt=prompt,expected=expect,passed=passed,
                chosen=actual,expected_colors=want,review=audit,
                **{k:r[k] for k in ("reason","completed","steps","success","plan","checkpoint")})


def init():
    global surface
    torch.set_num_threads(1)
    surface = SurfaceCheck()


def evaluate(out):
    if list(FAMILIES)!=SPEC["families"]:
        raise ValueError("family mismatch")
    with ProcessPoolExecutor(6,initializer=init) as pool:
        for name,fn in [("operations",operation),("geometry",geometry)]:
            rows = list(pool.map(fn,range(*SPEC[name])))
            report = dict(design=hashlib.sha256(PLAN.read_bytes()).hexdigest(),surface=SurfaceCheck().digest,rows=rows)
            if name=="geometry":
                objects = [o for r in rows for o in r["objects"]]
                report.update(measured=len(objects),accepted=sum(o["accepted"] for o in objects),
                    metrics={k:np.percentile([o[k] for o in objects],[50,95,100]).tolist()
                             for k in ("center_mm","jaw_deg","normal_deg")})
            else:
                report.update(passed=sum(r["passed"] for r in rows),completed=sum(r["success"] for r in rows))
            (out/(name+".json")).write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
