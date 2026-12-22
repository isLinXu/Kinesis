"""Offline LeRobot v3 paired-camera import. No downloads or hardware access."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor

SOURCES = {
    "droid_100": ("exterior_image_1_left","wrist_image_left"),
    "utokyo_xarm_pick_and_place": ("image","hand_image"),
    "austin_buds_dataset": ("image","wrist_image"),
    "taco_play": ("rgb_static","rgb_gripper"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def stream(path, fps, array):
    import av
    with av.open(str(path)) as video:
        track = video.streams.video[0]
        track.thread_count = 2
        if abs(float(track.average_rate)-fps)>.001:
            raise ValueError("unexpected camera rate")
        scaler = av.video.reformatter.VideoReformatter()
        for i,frame in enumerate(video.decode(video=0)):
            if frame.time is None or abs(frame.time*fps-i)>.1:
                raise ValueError((path.name,"camera discontinuity",i,frame.time))
            array[i] = scaler.reformat(frame,width=24,height=24,format="rgb24",threads=1).to_ndarray()
            if i+1==len(array):
                return
    raise ValueError("truncated video")


def check(a,b,episode,ids,frames,times,fps):
    if (not 0<=a<b<=len(ids) or not np.all(ids[a:b]==episode)
            or not np.array_equal(frames[a:b],np.arange(b-a))
            or not np.allclose(times[a:b]*fps,np.arange(b-a),atol=.01,rtol=0)):
        raise ValueError(("invalid telemetry",episode))


def grouped_split(rows,states,actions):
    """Connected components prevent transitive leaks between overlapping clips."""
    parent = list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    values = np.c_[states,actions]
    for i,r in enumerate(rows):
        for value in values[r["start"]:r["end"]]:
            j = seen.setdefault(value.tobytes(),i)
            parent[find(i)] = find(j)
    components = {}
    for i,r in enumerate(rows):
        r["group"] = find(i)
        if r["split"] not in ("duplicate","unlabeled"):
            components.setdefault(find(i),[]).append(r)
    groups = list(components.values())
    np.random.default_rng(21).shuffle(groups)
    total = sum(map(len,groups))
    index = 0
    for members in groups:
        split = "train" if index<.8*total else "validation" if index<.9*total else "test"
        for r in members:
            r["split"] = split
        index += len(members)
    return rows


def collect(job):
    import av
    root, out, name = job
    repo = root/("datasets--lerobot--"+name)
    rev = (repo/"refs/main").read_text().strip()
    src = repo/"snapshots"/rev
    path = out/name
    path.mkdir(parents=True,exist_ok=True)
    marker = path/"index.json"
    if marker.exists():
        prior = json.loads(marker.read_text())
        if prior["revision"]!=rev or any(digest(path/k)!=v for k,v in prior["files"].items()):
            raise ValueError("stale shard")
        with np.load(path/"signals.npz",allow_pickle=False) as signals:
            grouped_split(prior["episodes"],signals["state"],signals["action"])
        tmp = path/"index.tmp"
        tmp.write_text(json.dumps(prior))
        tmp.replace(marker)
        return prior
    fps = json.loads((src/"meta/info.json").read_text())["fps"]
    cams = ["videos/observation.images."+cam for cam in SOURCES[name]]
    meta = pq.read_table(src/"meta/episodes/chunk-000/file-000.parquet")
    rows = meta.select([k for k in meta.column_names if not k.startswith("stats/")]).to_pylist()
    tasks = {r["task_index"]:r.get("task") or r.get("__index_level_0__")
             for r in pq.read_table(src/"meta/tasks.parquet").to_pylist()}
    data = pq.read_table(src/"data/chunk-000/file-000.parquet")
    ids, frames, times, labels = [data[k].to_numpy() for k in ("episode_index","frame_index","timestamp","task_index")]
    available = len(ids)
    for c in cams:
        with av.open(str(src/c/"chunk-000/file-000.mp4")) as clip:
            available = min(available,clip.streams.video[0].frames)
    keep = []
    for row in rows:
        # Only the complete common prefix of the cached first video/data shards.
        if any(row[p+"/"+k] for p in ["data",*cams] for k in ("chunk_index","file_index")):
            break
        a,b,i = (row[k] for k in ("dataset_from_index","dataset_to_index","episode_index"))
        if b>available:
            break
        check(a,b,i,ids,frames,times,fps)
        if (a!=(keep[-1]["end"] if keep else 0) or b-a!=row["length"]
            or any(abs(row[c+"/"+k+"_timestamp"]*fps-t)>.1 for c in cams for k,t in (("from",a),("to",b)))
            or not np.all(labels[a:b]==labels[a])):
            raise ValueError((name,"misaligned episode",i))
        keep.append(dict(id=i,start=a,end=b,instruction=tasks[labels[a]],task=int(labels[a])))
    n = keep[-1]["end"]
    states,actions = [np.asarray(data[k][:n].to_pylist(),dtype="f") for k in ("observation.state","action")]
    if not np.isfinite(states).all() or not np.isfinite(actions).all() or actions.shape!=(n,7):
        raise ValueError("invalid state/action")
    # Quarantine repeated episodes before assigning overlap groups.
    seen = {}
    for j,r in enumerate(keep):
        sl = slice(r["start"],r["end"])
        key = hashlib.sha256(states[sl].tobytes()+actions[sl].tobytes()).hexdigest()
        split = "train" if j<.8*len(keep) else "validation" if j<.9*len(keep) else "test"
        r.update(split="unlabeled" if not r["instruction"].strip() else "duplicate" if key in seen else split, fingerprint=key)
        seen[key] = j
    grouped_split(keep,states,actions)
    np.savez(path/"signals.npz",state=states,action=actions,time=times[:n],episode=ids[:n])
    video = np.lib.format.open_memmap(path/"rgb.npy",mode="w+",dtype="u1",shape=(2,n,24,24,3))
    for j,c in enumerate(cams):
        stream(src/c/"chunk-000/file-000.mp4",fps,video[j])
        print(name,c,n,flush=True)
    video.flush()
    result = dict(name=name,revision=rev,source="lerobot/"+name,fps=fps,views=cams,
                  unavailable=len(rows)-len(keep),frames=n,episodes=keep,
                  files={k:digest(path/k) for k in ("signals.npz","rgb.npy")})
    tmp = path/"index.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(marker)
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--root",type=Path,default=Path.home()/".cache/huggingface/hub")
    args = p.parse_args()
    with ProcessPoolExecutor(4) as pool:
        result = list(pool.map(collect,[(args.root,args.out,n) for n in SOURCES]))
    (args.out/"manifest.json").write_text(json.dumps(result,indent=1))
