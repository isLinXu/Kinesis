"""Causal raw video replay with a sensor outage. Never writes to a device."""
from pathlib import Path
import sys
import json
import av
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.detail_policy import Shadow
from rua.detail import patches
from rua.aligned_vla import poses
from scipy.spatial.transform import Rotation
from benchmarks.collect_phase21 import digest


def stream(path,fps,start,end):
    with av.open(str(path)) as video:
        scalers = [av.video.reformatter.VideoReformatter() for _ in range(2)]
        for i,frame in enumerate(video.decode(video=0)):
            if i<start:
                continue
            if abs(frame.time*fps-i)>.1:
                raise ValueError("camera desynchronization")
            yield tuple(s.reformat(frame,width=n,height=n,format="rgb24",threads=1).to_ndarray()
                        for n,s in zip((96,24),scalers))
            if i+1==end:
                return


def evaluate(hub,src,cache,out):
    torch.set_num_threads(1)
    report = {}
    index = json.loads((cache/"index.json").read_text())
    for i,m in enumerate(json.loads((src/"manifest.json").read_text())):
        name = m["name"]
        row = next(r for r in m["episodes"] if r["split"]=="test")
        a,b = row["start"],row["end"]
        with np.load(src/name/"signals.npz",allow_pickle=False) as f:
            x,t = f["state"],f["time"]
        low = np.load(src/name/"rgb.npy",mmap_mode="r")
        cameras,features = [],[]
        for j,c in enumerate(m["views"]):
            path = hub/("datasets--lerobot--"+name)/"snapshots"/m["revision"]/c/"chunk-000/file-000.mp4"
            if digest(path)!=index["views"][2*i+j]["video"]:
                raise ValueError("video mismatch")
            cameras.append(stream(path,m["fps"],a,b))
            features.append(np.load(cache/(name+str(j)+".npy"),mmap_mode="r"))
        model = Shadow(name,out)
        counts,predicted = {},{}
        drop = a+5
        for k in range(a,b):
            frames,preview = map(np.stack,zip(*(next(cam) for cam in cameras)))
            np.testing.assert_array_equal(preview,low[:,k])
            for frame,ref in zip(frames,features):
                np.testing.assert_array_equal(patches(frame),ref[k,0])
            result = model.observe(t[k],None if k==drop else frames,preview,row["instruction"],x[k])
            status = result["status"]
            if result["motion_authorized"] or (status!="forecast" and "action" in result):
                raise ValueError("invalid shadow output")
            if k in (drop,drop+1,drop+2) and status!=["lost","warming","forecast"][k-drop]:
                raise ValueError((name,k,status))
            if status=="forecast":
                predicted[k] = result["pose"]
                np.testing.assert_allclose(np.linalg.det(result["pose"][:3,:3]),1.,atol=.001)
            counts[status] = counts.get(status,0)+1
        # Future poses are consulted only after the complete causal pass.
        horizon = round(.2*m["fps"])
        valid = np.any(x!=0,axis=1)
        if name=="austin_buds_dataset":
            valid &= np.any(x[:,8:]!=0,axis=1)
        ids = np.array([k for k in predicted if k+horizon<b and valid[k:k+horizon+1].all()])
        pos,rot = poses(name,x[ids+horizon])
        forecasts = np.stack([predicted[k] for k in ids])
        d = np.linalg.norm(pos-forecasts[:,:3,3],axis=1)
        angle = Rotation.from_matrix(rot.transpose(0,2,1)@forecasts[:,:3,:3]).magnitude()
        report[name] = dict(episode=row["id"],frames=b-a,counts=counts,valid=len(ids),
                            mm=float(d.mean()*1000),degrees=float(np.degrees(angle).mean()),
                            sample=dict(frame=int(ids[0]),pose=forecasts[0].tolist()))
        print(name,counts,flush=True)
    (out/"shadow.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
