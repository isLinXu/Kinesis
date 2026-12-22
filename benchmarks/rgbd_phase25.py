"""Synchronize registered TUM Freiburg 1 pairs and back-project measured depths."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import cv2
import numpy as np

K = np.array([[517.3,0.,318.6],[0.,516.5,255.3],[0.,0.,1.]])
DIST = np.array([.2624,-.9531,-.0054,.0026,1.1633])


def rays():
    v,u = np.mgrid[0:24,0:24]
    pixels = np.stack(((u+.5)*640/24-.5,(v+.5)*480/24-.5),axis=-1)
    xy = cv2.undistortPoints(pixels.reshape(-1,1,2),K,DIST).reshape(24,24,2)
    return np.concatenate((xy,np.ones_like(xy[:,:,:1])),axis=2).astype("f")


def associate(rgb,depth):
    # One-to-one matches ordered by timestamp discrepancy.
    candidates = sorted((abs(t-u),t,u) for t in rgb for u in depth if abs(t-u)<=.02)
    used_rgb,used_depth = set(),set()
    pairs = []
    for dt,t,u in candidates:
        if t not in used_rgb and u not in used_depth:
            used_rgb.add(t)
            used_depth.add(u)
            pairs.append((t,u))
    return sorted(pairs)


def project(depth):
    if depth.shape!=(480,640) or depth.dtype!=np.uint16:
        raise ValueError("expected 16 bit TUM depth")
    z = cv2.resize(depth,(24,24),interpolation=cv2.INTER_NEAREST_EXACT).astype("f")/5000.
    z[(z<.25)|(z>5.)] = 0.
    return z[...,None]*rays()


def collect(path,scene,out):
    cv2.setNumThreads(1)
    images = {"rgb":{},"depth":{}}
    with tarfile.open(path,mode="r|gz") as tar:
        for member in tar:
            p = Path(member.name)
            if not member.isfile() or p.suffix!=".png" or p.parent.name not in images:
                continue
            if p.parts[0]!="rgbd_dataset_freiburg1_"+scene:
                raise ValueError("scene mismatch")
            frame = cv2.imdecode(np.frombuffer(tar.extractfile(member).read(),np.uint8),cv2.IMREAD_UNCHANGED)
            if p.parent.name=="rgb":
                if frame.shape!=(480,640,3) or frame.dtype!=np.uint8:
                    raise ValueError("invalid color")
                frame = cv2.resize(frame,(96,96),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
            else:
                frame = project(frame)
            images[p.parent.name][float(p.stem)] = frame
    pairs = associate(**images)
    if len(pairs)<100:
        raise ValueError("too few synchronized pairs")
    dest = out/(scene+".npz")
    np.savez(dest,rgb=np.stack([images["rgb"][t] for t,u in pairs]),
             xyz=np.stack([images["depth"][u] for t,u in pairs]),time=np.array(pairs))
    def sha(file):
        with file.open("rb") as f:
            return hashlib.file_digest(f,"sha256").hexdigest()
    report = dict(scene=scene,archive=sha(path),sha256=sha(dest),pairs=len(pairs),
                  frames={k:len(v) for k,v in images.items()},max_skew=max(abs(t-u) for t,u in pairs))
    (out/(scene+".json")).write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    collect(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
