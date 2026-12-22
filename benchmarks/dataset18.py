"""Sharded kinematic demonstrations with explicit provenance and scene splits."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.multitask import TASKS, STAGES, SITES, prompt

# Positions and commands stored as signed 10 micrometre units.
SCALE = 100000
SPLITS = {"train":(180000,8192),"validation":(190000,512),"test":(191000,512)}


def shard(start,n):
    rng = np.random.default_rng(start)
    seeds = np.arange(start,start+n)
    task = seeds%5
    colors = np.array([rng.permutation(4) for _ in seeds])
    idx = rng.integers(0,2,n)
    raised = rng.integers(0,2,n)
    english = rng.integers(0,2,n)
    text = [prompt(c[i],t,en) for c,i,t,en in zip(colors,idx,task,english)]
    tcp = rng.uniform([.16,.07,.075],[.225,.155,.112],(n,2,3))
    tcp[:,0,0] *= -1
    pick = tcp[np.arange(n),idx]
    drop = np.c_[np.asarray(SITES)[task%4],np.full(n,.061)]
    drop[task==4] = pick[task==4]
    # Inspection returns the part to its support after lifting.
    def at(p,z):
        out = p.copy()
        out[:,2] = z
        return out
    home = np.tile([0.,-.02,.30],(n,1))
    end = at(home,.30+.08*raised)
    goals = [at(pick,.24),pick,pick,at(pick,.245),at(drop,.245+.135*raised),
             drop,drop,at(drop,.25+.13*raised),end,end]
    records = []
    pos = home.copy()
    for i,goal in enumerate(goals):
        limit = .014 if i in (3,4,5) else .017
        grip = {2:-1,6:1}.get(i,0)
        fixed = {2:9,6:10,9:12}.get(i)
        active = np.ones(n,bool)
        for k in range(100):
            diff = goal-pos
            d = np.linalg.norm(diff,axis=1)
            cmd = diff*np.minimum(.85,limit/np.maximum(1e-10,d))[:,None]
            after = pos+cmd*.76
            done = np.full(n,k+1==fixed) if fixed else (k>=1)&(np.linalg.norm(after-goal,axis=1)<.006)
            ids = np.flatnonzero(active)
            records.append(np.column_stack([ids,np.full(len(ids),i),pos[ids]*SCALE,cmd[ids]*SCALE,
                                            np.full(len(ids),grip),done[ids]]))
            pos[active] = after[active]
            active &= ~done
            if not active.any():
                break
        if active.any():
            raise ValueError("incomplete trace")
    steps = np.rint(np.concatenate(records)).astype(np.int32)
    steps = steps[np.argsort(steps[:,0],kind="stable")]
    return dict(seed=seeds,text=np.array(text),colors=colors[:,:2],idx=idx,task=task,raised=raised,
                tcp=tcp,goals=np.stack(goals,axis=1),steps=steps)


def build(out,splits=SPLITS):
    out.mkdir(parents=True,exist_ok=False)
    manifest = dict(schema=1,source="kinematic_teacher",scale=SCALE,tasks=TASKS,stages=STAGES,
                    columns="episode phase x y z dx dy dz grip end".split(),shards=[])
    for split,(start,count) in splits.items():
        for s in range(start,start+count,256):
            a = shard(s,min(256,start+count-s))
            name = f"{split}-{s}.npz"
            np.savez_compressed(out/name,**a)
            manifest["shards"].append(dict(file=name,split=split,start=s,count=len(a["seed"]),steps=len(a["steps"])))
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(sum(x["steps"] for x in manifest["shards"]))


if __name__=="__main__":
    build(Path(sys.argv[1]))
