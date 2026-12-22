"""Extract original dual-view frames without target normalization or target pretraining."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_phase21 import digest,SOURCES
from benchmarks.train_phase23 import measured
from rua.robot_imitation import instruction
from rua.aligned_vla import poses,relative,SCALE

PLAN = json.loads(Path(__file__).with_name("plan25.json").read_text())
CAMERAS = Path(__file__).parent/"results/phase24/cameras.json"


def collect(job):
    import av
    hub,src,out,m,i = job
    name = m["name"]
    path = src/name
    if digest(path/"signals.npz")!=m["files"]["signals.npz"]:
        raise ValueError("telemetry mismatch")
    with np.load(path/"signals.npz",allow_pickle=False) as f:
        x,ids = f["state"],f["episode"]
    (y,ok),missing = measured(name,x,ids,m["fps"])
    rows = [r for r in m["episodes"] if r["split"]=="train"]
    rng = np.random.default_rng(250+i)
    rng.shuffle(rows)
    labels = np.full(len(x),-1)
    lang = np.zeros((len(x),256),dtype="f")
    prev = np.zeros((len(x),6),dtype="f")
    for n,r in enumerate(rows+([r for r in m["episodes"] if r["split"]=="test"] if name==PLAN["target"] else [])):
        a,b = r["start"],r["end"]
        if not (ids[a:b]==r["id"]).all() or (labels[a:b]!=-1).any():
            raise ValueError("episode conflict")
        labels[a:b] = n+1 if r["split"]=="train" else 0
        lang[a:b] = instruction(r["instruction"])
        present = np.any(x[a:b]!=0,axis=1)
        if name=="austin_buds_dataset":
            present &= np.any(x[a:b,8:]!=0,axis=1)
        idx = np.flatnonzero(present[1:]&present[:-1])+a+1
        if len(idx):
            p,R = poses(name,x[idx])
            q,S = poses(name,x[idx-1])
            prev[idx] = -relative(p,R,q,S)*(.2*m["fps"])/SCALE
    select = np.flatnonzero(ok&(labels>=0))
    if name!=PLAN["target"]:
        select = np.sort(rng.choice(select,PLAN["donor_frames"],replace=False))
    frames = np.empty((len(select),2,96,96,3),dtype="u1")
    camera = json.loads(CAMERAS.read_text())
    for j,view in enumerate(m["views"]):
        file = hub/("datasets--lerobot--"+name)/"snapshots"/m["revision"]/view/"chunk-000/file-000.mp4"
        if digest(file)!=camera["views"][2*i+j]["video"]:
            raise ValueError("camera mismatch")
        with av.open(str(file)) as clip:
            clip.streams.video[0].thread_count = 2
            scaler = av.video.reformatter.VideoReformatter()
            cursor = 0
            for k,frame in enumerate(clip.decode(video=0)):
                if k!=select[cursor]:
                    continue
                if abs(frame.time*m["fps"]-k)>.1:
                    raise ValueError("desynchronized")
                frames[cursor,j] = scaler.reformat(frame,width=96,height=96,format="rgb24",threads=1).to_ndarray()
                cursor += 1
                if cursor==len(select):
                    break
            if cursor!=len(select):
                raise ValueError("incomplete stream")
    dest = out/(name+".npz")
    np.savez(dest,rgb=frames,words=lang[select],prev=prev[select],y=y[select],rank=labels[select],
             episode=ids[select],frame=select)
    print(name,len(select),flush=True)
    return dict(name=name,frames=len(select),sha256=digest(dest),missing=missing)


if __name__=="__main__":
    hub,src,out = map(Path,sys.argv[1:])
    manifest = json.loads((src/"manifest.json").read_text())
    if digest(src/"manifest.json")!=json.loads(CAMERAS.read_text())["source"] or [r["name"] for r in manifest]!=list(SOURCES):
        raise ValueError("source mismatch")
    out.mkdir(parents=True,exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        log = list(pool.map(collect,[(hub,src,out,m,i) for i,m in enumerate(manifest)]))
    (out/"index.json").write_text(json.dumps(log,indent=2))
