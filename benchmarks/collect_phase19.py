"""Collect continuous MuJoCo contact demonstrations or check a declared external file."""
import sys
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.interaction import Session
from rua.interaction_data import pack,validate,read
from rua.multitask import prompt


def instruction(i):
    rng = np.random.default_rng(i)
    colors = rng.permutation(3)
    sites = [i%2,4,1-i%2]
    if i%4>=2:
        sites = [2+i%2,3-i%2,4]
    return ";".join(prompt(c,t,i%2) for c,t in zip(colors,sites))


def collect(args):
    out,i = args
    split = "train" if i<18 else "validation" if i<21 else "test"
    fault = "jam" if i in (5,20,23) else "miss" if i%3==1 else None
    seed = 211000+i
    s = Session(seed,instruction(i),fault,record=True)
    r = s.run()
    name = str(seed)+".npz"
    if s.samples:
        data = validate(pack(s,r),"mujoco")
        np.savez_compressed(out/name,**data)
        read(out/name)
    print(seed,split,fault,r["reason"],r["steps"],flush=True)
    return dict(seed=seed,split=split,fault=fault,program=s.text,file=name if s.samples else None,
                frames=len(s.frames),**{k:r[k] for k in ("reason","completed","steps","success","relocks")})


if __name__=="__main__":
    if sys.argv[1]=="--validate-physical":
        a = read(sys.argv[2],"physical_declared")
        print("Declared external session",a["session"],len(a["time"]))
    else:
        out = Path(sys.argv[1])
        out.mkdir(exist_ok=False)
        with ProcessPoolExecutor(6) as pool:
            rows = list(pool.map(collect,[(out,i) for i in range(24)]))
        (out/"manifest.json").write_text(json.dumps(dict(source="mujoco",episodes=rows),indent=2,ensure_ascii=False))
