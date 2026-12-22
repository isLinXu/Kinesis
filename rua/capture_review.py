"""Offline admission review for an existing passive capture. Never enables motion."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .passive_capture import synchronize,STREAMS


def inspect(path,profile):
    """Audit a pinned archive using externally supplied per-device data constraints."""
    if not path.is_file():
        raise ValueError("missing capture")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
        if digest!=profile["sha256"]:
            raise ValueError("recording mismatch")
        stream.seek(0)
        with np.load(stream,allow_pickle=False) as archive:
            payload = {k:archive[k] for k in archive.files}
    raw = json.loads(payload["metadata"].item())
    meta,report = raw["meta"],raw["report"]
    if meta["source"]!=report["source"] or meta["source"] not in ("hardware","synthetic","replay"):
        raise ValueError("invalid recording source")
    for k in ("robot","camera","clock_id","shape","K","depth_unit_m","state_convention","action_convention"):
        if not profile[k] or meta[k]!=profile[k]:
            raise ValueError("profile mismatch: "+k)
    n = len(payload["action"])
    if n<2 or n!=report["matched"] or not meta["registered"]:
        raise ValueError("invalid record length")
    mapped,budget = [],[]
    for key in STREAMS:
        seq = payload[key+"_seq"]
        t = payload[key+"_device_ns"]
        if (t.shape!=(n,) or seq.shape!=(n,) or seq.dtype.kind!="i" or t.dtype.kind!="i"
                or np.any(seq<0) or np.any(np.diff(seq)<=0)):
            raise ValueError("invalid packet order")
        stamps,stats = synchronize(t.tolist(),raw["anchors"][key])
        mapped.append(stamps)
        budget.append(stats["max_residual_ns"])
    times = np.stack(mapped,axis=1)
    if not np.array_equal(times,payload["host_ns"]):
        raise ValueError("timestamp mismatch")
    age = times[:,3:]-times[:,:3]
    bounds = np.array(budget[:3])+budget[3]
    skew = np.abs(times[:,0]-times[:,1])
    if ((age<bounds).any() or (age+bounds>20000000).any() or (skew+sum(budget[:2])>5000000).any()
            or age.max()!=report["max_age_ns"] or skew.max()!=report["max_skew_ns"]):
        raise ValueError("clock envelope")
    rgb,z = payload["rgb"],payload["depth"]
    if (z.shape!=(n,*meta["shape"]) or rgb.shape!=(*z.shape,3) or rgb.dtype!=np.uint8
            or not np.isfinite(z).all() or np.any(z<0)):
        raise ValueError("invalid images")
    received = report["streams"]["action"]["received"]
    if received<n or report["rejected"]!=received-n:
        raise ValueError("action ledger")
    coverage = n/received
    depth_valid = float((z>0).mean((1,2)).min())
    longest = int(np.diff(times[:,3]).max())
    reasons = []
    if not (0<profile["min_coverage"]<=1 and 0<profile["min_depth"]<=1
            and profile["max_gap_ns"]>0 and profile["min_frames"]>=2):
        raise ValueError("invalid admission profile")
    if coverage<profile["min_coverage"] or n<profile["min_frames"]:
        reasons.append("insufficient_frames")
    if depth_valid<profile["min_depth"]:
        reasons.append("depth_dropout")
    if longest>profile["max_gap_ns"]:
        reasons.append("timing_gap")
    for key in ("state","action"):
        limits = np.asarray(profile[key+"_bounds"],float)
        a = payload[key]
        if (a.shape!=(n,meta[key+"_dim"]) or limits.shape!=(a.shape[1],2) or
                not np.isfinite(limits).all() or not (limits[:,0]<limits[:,1]).all() or not np.isfinite(a).all()):
            raise ValueError("invalid channel schema")
        if (a<limits[:,0]).any() or (a>limits[:,1]).any():
            reasons.append(key+"_range")
    return dict(sha256=digest,source=meta["source"],frames=n,coverage=coverage,minimum_depth_fraction=depth_valid,
                max_gap_ns=longest,reasons=reasons,quality_passed=not reasons,
                requires_site_review=True,motion_authorized=False)


if __name__=="__main__":
    import sys
    print(json.dumps(inspect(Path(sys.argv[1]),json.loads(Path(sys.argv[2]).read_text())),indent=2))
