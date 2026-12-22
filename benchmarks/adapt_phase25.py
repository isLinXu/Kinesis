"""Leave-one-source-out xArm readouts. No validation or test driven model selection."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase25 import PLAN,SPEC,read,digest
from rua.pyramid import load,adapt,SCALE


def metrics(value,truth):
    pred,actual = value.numpy()*SCALE,truth.numpy()*SCALE
    angles = lambda v: Rotation.from_rotvec(v[:,3:])
    err = (angles(pred).inv()*angles(actual)).magnitude()
    return dict(mm=float(np.linalg.norm(pred[:,:3]-actual[:,:3],axis=1).mean()*1000),
                degrees=float(np.degrees(err).mean()))


def support(rank,episodes,shots):
    use = (rank>0)&(rank<=shots)
    if (len(torch.unique(episodes[use]))!=shots or
            torch.isin(episodes[use],episodes[rank==0]).any()):
        raise ValueError("incomplete or overlapping demonstration set")
    return use


@torch.inference_mode()
def embed(net,rgb,words,prev):
    rows = []
    for a,b,c in zip(rgb.split(96),words.split(96),prev.split(96)):
        rows.append(net(a,b,c))
    return tuple(torch.cat(group) for group in zip(*rows))


def run(src,cache,out,arm):
    torch.set_num_threads(2)
    meta = json.loads((out/(arm+".json")).read_text())
    name = SPEC["target"]
    if name in meta["donors"] or meta["plan"]!=digest(PLAN) or meta["cache"]!=digest(cache/"index.json"):
        raise ValueError("training isolation")
    record, = [v for v in json.loads((cache/"index.json").read_text()) if v["name"]==name]
    m, = [v for v in json.loads((src/"manifest.json").read_text()) if v["name"]==name]
    data = read(cache/(name+".npz"),record["sha256"],("rgb","words","prev","y","rank","episode","frame"))
    rgb,words,prev,y,rank,episodes,frames = data
    splits = {r["id"]:r["split"] for r in m["episodes"]}
    if any(splits[e]!=("test" if r==0 else "train") for e,r in zip(episodes.tolist(),rank.tolist())):
        raise ValueError("split drift")
    test = rank==0
    masks = {k:support(rank,episodes,k) for k in SPEC["shots"]}
    x = test|masks[max(masks)]
    truth = y[test]
    result = dict(target=name,fps=m["fps"],shots=SPEC["shots"],models=[],test_frames=len(truth),
                  test_episodes=torch.unique(episodes[test]).tolist(),protocol=digest(PLAN),
                  still=metrics(torch.zeros_like(truth),truth),velocity=metrics(prev[test],truth))
    predictions = {k:[] for k in masks}
    for item in meta["runs"]:
        net = load(out,item["file"],item["digest"])
        base,features = embed(net,rgb[x],words[x],prev[x])
        adapters = {}
        for k,use in masks.items():
            w = adapt(features[use[x]],y[use]-base[use[x]])
            predictions[k].append(base[test[x]]+features[test[x]]@w)
            adapters[str(k)] = w.numpy()
        dest = out/f"{arm}-{item['seed']}-readout.npz"
        np.savez_compressed(dest,**adapters)
        result["models"].append(dict(**item,adapter=dest.name,adapter_digest=digest(dest)))
    result["scores"] = {}
    for k,values in predictions.items():
        use = masks[k]
        avg = torch.stack(values).mean(0)
        result["scores"][str(k)] = dict(frames=int(use.sum()),episodes=torch.unique(episodes[use]).tolist(),
            ensemble=metrics(avg,truth),individual=[metrics(p,truth) for p in values],
            per_episode={str(int(e)):metrics(avg[episodes[test]==e],truth[episodes[test]==e])
                         for e in torch.unique(episodes[test])})
    filename = "adaptation.json" if arm=="joint" else "motion_only.json"
    (out/filename).write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
