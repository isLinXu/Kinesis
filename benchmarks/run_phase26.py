"""Fresh paired environments, no training or tuning in this runner."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.run_phase25 import init,run
from benchmarks.fetch_phase25 import run as fetch,MODES
from rua.consensus_task import ConsensusSession
from rua.action_space import decode

SPEC = dict(operations=[262000,262064],faults=["turn","combo","reacquire","miss","slip","blind","jam","opaque"])


def panda(seed):
    r = run(seed,SPEC,ConsensusSession)
    if r["fault"] in ("combo","turn"):
        r["passed"] &= any(e["task"]=="depth_check" and e["scans"]==3 for e in r["plan"])
    return r


def transform(a):
    a = np.clip(a,-1.,1.)
    return decode(np.r_[a[:3]*.05,np.zeros(3),a[3]],np.eye(3),"fetch")


def external(seed):
    import gymnasium as gym
    import gymnasium_robotics as robotics
    gym.register_envs(robotics)
    env = gym.make("FetchPickAndPlace-v4")
    try:
        return [fetch(env,seed,m,False,transform) for m in MODES]
    finally:
        env.close()


def evaluate(out):
    with ProcessPoolExecutor(5,initializer=init) as pool:
        for name,func,seeds in [("panda",panda,range(*SPEC["operations"])),("fetch",external,range(263000,263064))]:
            rows = list(pool.map(func,seeds))
            if name=="fetch":
                rows = sum(rows,[])
            (out/(name+".json")).write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False,indent=2))


if __name__=="__main__":
    evaluate(Path(sys.argv[1]))
