"""Read-only RGB-D demonstration recorder. No robot command transport."""
import base64
import json
import os
from pathlib import Path
import tempfile
import numpy as np
from .sync_demo import align

STREAMS = ("rgb","depth","state","action")


def integer(value):
    if type(value)!=int or not 0<=value<2**63:
        raise ValueError("invalid clock or sequence")
    return value


def synchronize(times,anchors):
    """Fit a device-to-host clock map, disallow extrapolation and excessive drift."""
    if len(anchors)<4:
        raise ValueError("insufficient clock anchors")
    pairs = np.array([[integer(t),integer(h)] for t,h in anchors],dtype=np.int64)
    ts = np.array([integer(t) for t in times],dtype=np.int64)
    if (not len(ts) or np.any(np.diff(pairs,axis=0)<=0) or np.any(np.diff(ts)<=0)
            or ts[0]<pairs[0,0] or ts[-1]>pairs[-1,0]):
        raise ValueError("unbracketed or unordered clock")
    x,y = (pairs-pairs[0]).astype(float).T
    slope,bias = np.polyfit(x,y,1)
    residual = int(np.ceil(np.max(abs(x*slope+bias-y))))
    if abs(slope-1)>.0005 or residual>500000:
        raise ValueError("clock drift or jitter")
    mapped = np.rint((ts-pairs[0,0])*slope+bias).astype(np.int64)+pairs[0,1]
    if (mapped<0).any() or np.any(np.diff(mapped)<=0):
        raise ValueError("invalid converted time")
    return mapped,dict(ppm=float((slope-1)*1e6),max_residual_ns=residual)


def decode(key,value,meta):
    if key in ("rgb","depth"):
        import cv2
        raw = base64.b64decode(value,validate=True)
        h,w = meta["shape"]
        if (raw[:8]!=b"\x89PNG\r\n\x1a\n" or int.from_bytes(raw[16:20],"big")!=w
                or int.from_bytes(raw[20:24],"big")!=h):
            raise ValueError("unexpected PNG geometry")
        img = cv2.imdecode(np.frombuffer(raw,"u1"),cv2.IMREAD_UNCHANGED)
        if key=="rgb" and img is not None and img.shape==(h,w,3) and img.dtype==np.uint8:
            return img[:,:,::-1].copy()
        if key=="depth" and img is not None and img.shape==(h,w) and img.dtype==np.uint16:
            depth = img.astype("f")*meta["depth_unit_m"]
            if np.any(depth>0) and np.isfinite(depth).all():
                return depth
        raise ValueError("invalid sensor image")
    vector = np.asarray(value,dtype="f")
    if vector.shape!=(meta[key+"_dim"],) or not np.isfinite(vector).all():
        raise ValueError("invalid robot vector")
    return vector


def record(lines,path):
    """One bounded episode. Inputs may interleave but each stream must be ordered."""
    path = Path(path)
    lines = iter(lines)
    meta = json.loads(next(lines))
    if (meta["source"] not in ("hardware","replay","synthetic") or meta["registered"] is not True
            or any(not isinstance(meta[k],str) or not meta[k].strip() for k in
                   ("camera","robot","instruction","action_convention","state_convention","clock_id"))
            or len(meta["shape"])!=2 or any(not 0<integer(n)<=4096 for n in meta["shape"])
            or not 0<meta["depth_unit_m"]<=.1
            or any(not 0<integer(meta[k+"_dim"])<=512 for k in ("action","state"))):
        raise ValueError("invalid metadata")
    K = np.asarray(meta["K"],float)
    if (K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0
            or not np.allclose(K[2],[0,0,1]) or np.linalg.det(K)<=0):
        raise ValueError("invalid intrinsics")
    rows = {k:[] for k in STREAMS}
    anchors = {k:[] for k in STREAMS}
    size = 0
    for line in lines:
        size += len(line)
        if size>256*1024**2:
            raise ValueError("episode too large")
        row = json.loads(line)
        key = row["stream"]
        if key not in rows:
            raise ValueError("unknown stream")
        if "host_ns" in row:
            anchors[key].append((row["device_ns"],row["host_ns"]))
            continue
        seq = integer(row["seq"])
        if rows[key] and seq<=rows[key][-1]["seq"]:
            raise ValueError("duplicate or reordered packet")
        rows[key].append(row)
    times,stats = {},{}
    for k,packets in rows.items():
        times[k],stats[k] = synchronize([r["device_ns"] for r in packets],anchors[k])
        stats[k].update(received=len(packets),internal_gaps=packets[-1]["seq"]-packets[0]["seq"]+1-len(packets))
    indices = align(*(times[k] for k in STREAMS))
    if not len(indices):
        raise ValueError("no aligned samples")
    stamps = np.column_stack([times[k][j] for k,j in zip(STREAMS,indices.T)])
    # Require causal order even under the fitted residual envelope.
    budgets = np.array([stats[k]["max_residual_ns"] for k in STREAMS])
    age = stamps[:,3:]-stamps[:,:3]
    margin = budgets[:3]+budgets[3]
    keep = ((age>=margin)&(age+margin<=20_000_000)).all(1)
    keep &= abs(stamps[:,0]-stamps[:,1])+budgets[:2].sum()<=5_000_000
    indices,stamps = indices[keep],stamps[keep]
    if not len(indices):
        raise ValueError("clock uncertainty too high")
    if len(indices)*np.prod(meta["shape"])*7>512*1024**2:
        raise ValueError("decoded episode too large")
    payload = dict(host_ns=stamps)
    for k,ids in zip(STREAMS,indices.T):
        chosen = [rows[k][i] for i in ids]
        payload[k] = np.stack([decode(k,row["value"],meta) for row in chosen])
        for field in ("seq","device_ns"):
            payload[k+"_"+field] = np.array([r[field] for r in chosen],dtype=np.int64)
    report = dict(source=meta["source"],matched=len(indices),rejected=len(rows["action"])-len(indices),
                  max_age_ns=int(age[keep].max()),max_skew_ns=int(abs(stamps[:,0]-stamps[:,1]).max()),streams=stats)
    payload["metadata"] = json.dumps(dict(meta=meta,anchors=anchors,report=report),allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        temp = Path(f.name)
        try:
            np.savez(f,**payload)
            f.flush()
            os.fsync(f.fileno())
            os.link(temp,path)
        finally:
            temp.unlink(missing_ok=True)
    return report


if __name__=="__main__":
    import sys
    print(json.dumps(record(sys.stdin,sys.argv[1]),indent=2))
