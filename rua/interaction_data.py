"""Validated, pickle-free recordings. Offline validation does not certify hardware."""
from pathlib import Path
import numpy as np
from .multitask import STAGES,parse

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase19"


def pack(session,result):
    ids,text,state,stage,action,held,after,failed = map(np.array,zip(*session.samples))
    ticks,rgb,depth = map(np.array,zip(*session.frames))
    steps = [e for e in session.ep.events if e["kind"]=="step"]
    return dict(version=np.array(1),source=np.array("mujoco"),session=np.array(str(session.seed)),
                success=np.array(result["success"]),reason=np.array(result["reason"]),
                time=np.arange(len(steps))*.04,frame_time=ticks*.04,frame=ids,
                rgb=rgb,depth=depth,language=text,state=state,stage=stage,action=action,
                rotation=np.array([e["command"]["rotation"] for e in steps]),
                joints=np.array([e["scene"]["q"] for e in steps]),held=held,after=after,failed=failed)


def validate(a,source):
    if (source not in ("mujoco","physical_declared") or a["source"].item()!=source
            or a["version"].item()!=1 or not str(a["session"].item()).strip()):
        raise ValueError("invalid recording identity")
    if source=="physical_declared" and any(not str(a[k].item()).strip() for k in ("robot_id","camera_id","calibration_id")):
        raise ValueError("missing declared device identity")
    n,m = len(a["time"]),len(a["frame_time"])
    if not (1<=m<=n<=50000):
        raise ValueError("invalid recording length")
    for k,shape in dict(time=(n,),frame_time=(m,),frame=(n,),rgb=(m,64,76,3),depth=(m,64,76),
                        state=(n,14),stage=(n,),action=(n,4),rotation=(n,3,3),joints=(n,7),
                        held=(n,),after=(n,3),failed=(n,),language=(n,)).items():
        v = a[k]
        if v.shape!=shape or (k!="language" and not np.isfinite(v).all()):
            raise ValueError("invalid "+k)
    if (a["rgb"].dtype!=np.uint8 or a["depth"].dtype!=np.uint16 or
            not np.issubdtype(a["frame"].dtype,np.integer) or not np.issubdtype(a["stage"].dtype,np.integer)
            or any(a[k].dtype!=bool for k in ("success","held","failed"))
            or not np.isin(a["stage"],range(len(STAGES))).all()
            or a["frame"].min()<0 or a["frame"].max()>=m):
        raise ValueError("invalid labels")
    for clause in np.unique(a["language"]):
        if parse(str(clause))[0]>=3:
            raise ValueError("unsupported target color")
    dt = np.diff(a["time"])
    lag = a["time"]-a["frame_time"][a["frame"]]
    if (np.any(dt<=0) or np.any(dt>.1) or np.any(np.diff(a["frame_time"])<=0)
            or np.any(np.diff(a["frame"])<0) or lag.min()<-1e-6 or lag.max()>(.08 if source=="physical_declared" else .48)
            or np.any(a["depth"].max(axis=(1,2))==0)):
        raise ValueError("unsynchronized observations")
    rot = a["rotation"]
    if (np.linalg.norm(a["action"][:,:3],axis=1).max()>.01701
            or not np.isin(a["action"][:,3],[-1.,0.,1.]).all() or not np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=1e-5)
            or np.any(np.linalg.det(rot)<.999)):
        raise ValueError("invalid controls")
    if np.any(a["state"][:,6]<0) or np.any(a["state"][:,6]>1):
        raise ValueError("invalid gripper state")
    if a["success"].item() and (set(a["stage"])!=set(range(10)) or not a["held"].any()
                               or a["held"][-1] or not np.any(a["state"][:,7:11]>0)):
        raise ValueError("missing interaction evidence")
    return a


def read(path,source="mujoco"):
    with np.load(path,allow_pickle=False) as f:
        return validate(dict(f),source)
