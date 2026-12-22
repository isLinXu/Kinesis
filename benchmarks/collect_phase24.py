"""Decode original paired clips at a common scale, never enlarge the phase 21 cache."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import json
import av
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.detail import patches
from benchmarks.collect_phase21 import digest,SOURCES


def extract(job):
    root,out,meta,j = job
    name = meta["name"]
    key = name+str(j)
    src = root/("datasets--lerobot--"+name)/"snapshots"/meta["revision"]
    path = src/meta["views"][j]/"chunk-000/file-000.mp4"
    cv2.setNumThreads(1)
    dest = out/(key+".npy")
    x = np.lib.format.open_memmap(dest,mode="w+",dtype="u1",shape=(meta["frames"],2,16,16,4))
    check = []
    with av.open(str(path)) as clip:
        track = clip.streams.video[0]
        track.thread_count = 2
        if abs(float(track.average_rate)-meta["fps"])>.001:
            raise ValueError("unexpected camera rate")
        scaler = av.video.reformatter.VideoReformatter()
        for i,frame in enumerate(clip.decode(video=0)):
            if frame.time is None or abs(frame.time*meta["fps"]-i)>.1:
                raise ValueError("camera discontinuity")
            rgb = scaler.reformat(frame,width=96,height=96,format="rgb24",threads=1).to_ndarray()
            x[i,0],x[i,1] = patches(rgb),patches(rgb,True)
            if i==0:
                check.append(rgb)
            if i+1==len(x):
                break
        else:
            raise ValueError("truncated video")
        native = [track.width,track.height]
    x.flush()
    np.save(out/(key+"-first.npy"),check[0])
    print(key,native,len(x),flush=True)
    return dict(key=key,native=native,count=len(x),video=digest(path),features=digest(dest))


if __name__=="__main__":
    root,source,out = map(Path,sys.argv[1:])
    out.mkdir(parents=True,exist_ok=False)
    manifest = json.loads((source/"manifest.json").read_text())
    if [m["name"] for m in manifest]!=list(SOURCES):
        raise ValueError("source mismatch")
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(extract,[(root,out,m,j) for m in manifest for j in (0,1)]))
    (out/"index.json").write_text(json.dumps(dict(source=digest(source/"manifest.json"),views=rows),indent=2))
