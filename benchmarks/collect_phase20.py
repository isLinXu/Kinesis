"""Resumable collection with stable scene splits independent of worker count."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rua.interaction import Session
from rua.interaction_data import pack, read, validate
from rua.multitask import prompt
from rua.shape_world import ShapeWorld


def spec(i):
    slot = i % 10
    split = "train" if slot < 8 else "validation" if slot == 8 else "test"
    block, index = divmod(i, 9000)
    seed = 220000 + block*10000 + (9000+index//10 if slot == 9 else index)
    rng = np.random.default_rng(seed)
    colors = rng.permutation(3)
    sites = [int(rng.integers(5)), 4]
    text = ";".join(prompt(c, s, (i//3)%2) for c,s in zip(colors, sites))
    fault = {1:"miss", 5:"slip", 17:"jam"}.get(i%25)
    return seed, split, text, fault


def collect(job):
    out, i = job
    seed, split, text, fault = spec(i)
    path = out/f"{seed}.npz"
    if not path.exists():
        session = Session(seed, text, fault, record=True, world=ShapeWorld)
        result = session.run()
        if not session.samples:
            return dict(seed=seed, split=split, success=False, file=None, reason=result["reason"],
                        steps=0, frames=0, program=text, fault=fault)
        data = validate(pack(session, result), "mujoco")
        with tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
            np.savez_compressed(f, **data, scene_version=15, program=text, fault=fault or "")
        Path(f.name).replace(path)
    a = read(path)
    if (a["scene_version"]!=15 or str(a["session"])!=str(seed) or
            str(a["program"])!=text or str(a["fault"])!=(fault or "")):
        raise ValueError("stale recording")
    print(seed, split, a["reason"], len(a["time"]), flush=True)
    return dict(seed=seed, split=split, success=bool(a["success"]), file=path.name,
                reason=str(a["reason"]), steps=len(a["time"]), frames=len(a["rgb"]),
                program=text, fault=fault, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if not 1 <= args.count <= 702000:
        p.error("invalid count")
    args.out.mkdir(parents=True, exist_ok=True)
    previous = args.out/"manifest.json"
    existing = json.loads(previous.read_text())["episodes"] if previous.exists() else []
    if len(existing)>args.count:
        p.error("refusing to shrink an existing corpus")
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for start in range(0,args.count,256):
            jobs = ((args.out,i) for i in range(start,min(start+256,args.count)))
            for row in pool.map(collect,jobs):
                if len(rows)<len(existing) and row!=existing[len(rows)]:
                    raise ValueError("record changed since previous collection")
                rows.append(row)
    tmp = args.out/"manifest.tmp"
    tmp.write_text(json.dumps(dict(source="mujoco", version=15, episodes=rows), ensure_ascii=False, indent=2))
    tmp.replace(args.out/"manifest.json")
