"""Isolate geometry and learned first actions on new poses, without VLM or rollout."""
import sys
import json
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.offline_policy import DATA
from rua.pixel_actor import features,predict
from rua.visual_scene import FoundationPanda
from rua.reconstruction import scan
from rua.visual_pick import Blocked,HOME


def probe(seed):
    model = json.loads((DATA/"pixel.json").read_text())
    env = FoundationPanda(seed)
    f = features(env.rgbd())
    try:
        rows = scan(env)
    except Blocked as exc:
        return [dict(seed=seed,error=str(exc))]
    results = []
    for i,row in enumerate(rows):
        obj = env.objects[f"body_{i}"]
        axis = env.data.body(obj.obj_id).xmat.reshape(3,3)[:,2]
        tcp = obj.pos+.019*axis
        delta = np.r_[tcp[:2],.24]-HOME
        prompt = "move the "+row["color"]+" block to the left"
        err = np.linalg.norm(predict(model,f,prompt,np.asarray(HOME))-.017*delta/np.linalg.norm(delta))
        down = np.asarray(row["pose"]["rotation"])[:,2]
        angle = np.degrees(np.arccos(np.clip(-axis@down,-1,1)))
        results.append(dict(seed=seed,color=row["color"],action_mm=round(1000*err,4),
            tcp_mm=round(1000*np.linalg.norm(row["pose"]["tcp"]-tcp),4),normal_deg=round(angle,4)))
    return results


if __name__=="__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = sum(pool.map(probe,range(171000,171032)),[])
    with open(sys.argv[1],"x") as out:
        json.dump(rows,out,indent=2,allow_nan=False)
    print([r for r in rows if "error" in r])
    for k in ("action_mm","tcp_mm","normal_deg"):
        print(k,np.percentile([r[k] for r in rows if k in r],[50,95,100]))
