"""Independent adapter replay, support sensitivity and frozen inference ablations."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.adapt_phase25 import metrics,embed,read,digest,SPEC
from rua.pyramid import FewShot,load,adapt,SCALE


@torch.inference_mode()
def audit(src,cache,out):
    torch.set_num_threads(2)
    name = SPEC["target"]
    item, = [r for r in json.loads((cache/"index.json").read_text()) if r["name"]==name]
    rgb,words,prev,y,rank,ids,frames = read(cache/(name+".npz"),item["sha256"],
                                            ("rgb","words","prev","y","rank","episode","frame"))
    test = rank==0
    truth = y[test]
    info = json.loads((src/name/"index.json").read_text())
    if digest(src/name/"signals.npz")!=info["files"]["signals.npz"]:
        raise ValueError("changed observations")
    with np.load(src/name/"signals.npz",allow_pickle=False) as f:
        state = f["state"]
    test_rows = {r["id"]:r for r in info["episodes"] if r["split"]=="test"}
    if set(ids[test].tolist())!=set(test_rows) or torch.isin(ids[~test],ids[test]).any():
        raise ValueError("split contamination")
    pool = torch.unique(ids[~test]).numpy()
    orders = [np.random.default_rng(25000+j).permutation(pool) for j in range(10)]
    report = dict(target=name,support_draws=[order[:20].tolist() for order in orders])
    for arm,label in (("joint","adaptation"),("motion","motion_only")):
        meta = json.loads((out/(label+".json")).read_text())
        if name in json.loads((out/(arm+".json")).read_text())["donors"]:
            raise ValueError("target seen during pretraining")
        nets = [load(out,r["file"],r["digest"]) for r in meta["models"]]
        cached = [embed(n,rgb,words,prev) for n in nets]
        results = {}
        for k in SPEC["shots"]:
            trials = []
            for order in orders:
                mask = torch.isin(ids,torch.from_numpy(order[:k]))
                pred = [base[test]+z[test]@adapt(z[mask],y[mask]-base[mask]) for base,z in cached]
                trials.append(metrics(torch.stack(pred).mean(0),truth))
            results[str(k)] = {v:dict(mean=float(np.mean([r[v] for r in trials])),
                                      std=float(np.std([r[v] for r in trials]))) for v in ("mm","degrees")}
        report[arm] = results
        if arm!="joint":
            continue
        for shots in SPEC["shots"]:
            model = FewShot(shots,out)
            values = []
            for i,(_,w) in enumerate(model.models):
                base,z = cached[i]
                mask = (rank>0)&(rank<=shots)
                torch.testing.assert_close(w,adapt(z[mask],y[mask]-base[mask]),atol=1e-5,rtol=1e-5)
                values.append(base[test]+z[test]@w)
            predicted = torch.stack(values).mean(0)
            for key,value in metrics(predicted,truth).items():
                np.testing.assert_allclose(value,meta["scores"][str(shots)]["ensemble"][key],atol=1e-5)
            for episode,row in test_rows.items():
                ix = torch.where(ids[test]==episode)[0]
                for j in (ix[0],ix[-1]):
                    t = int(frames[test][j])
                    result = model.predict(rgb[test][j].numpy(),row["instruction"],state[t],
                                           None if row["start"]==t else state[t-1])
                    np.testing.assert_allclose(result["body_delta"],predicted[j].numpy()*SCALE,atol=1e-5)
                    if result["motion_authorized"]:
                        raise ValueError("offline only")
        report["checked_frames"] = len(SPEC["shots"])*len(test_rows)*2
        report["ablations"] = {}
        for condition in ("intact","no_rgb","no_text","no_velocity","no_fine","no_middle","no_context"):
            preds = []
            for net,w in model.models:
                color = rgb[test] if condition!="no_rgb" else torch.full_like(rgb[test],128)
                text = words[test] if condition!="no_text" else torch.zeros_like(words[test])
                speed = prev[test] if condition!="no_velocity" else torch.zeros_like(prev[test])
                level = dict(no_fine=0,no_middle=1,no_context=2).get(condition)
                chunks = []
                for args in zip(color.split(64),text.split(64),speed.split(64)):
                    base,z = net(*args,scale=level)
                    chunks.append(base+z@w)
                preds.append(torch.cat(chunks))
            report["ablations"][condition] = metrics(torch.stack(preds).mean(0),truth)
    (out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
