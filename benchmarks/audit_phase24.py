"""Held-out scoring with paired source interventions and episode-resampled errors."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase24 import dataset,inputs,predict,digest,PLAN,SPEC
from rua.detail_policy import Forecast,load_model,SCALE


def errors(p,y):
    def angles(x):
        return Rotation.from_rotvec(x[:,3:6]*SCALE[3:])
    return np.column_stack((1000*np.linalg.norm((p[:,:3]-y[:,:3])*SCALE[:3],axis=1),
                            np.degrees((angles(p).inv()*angles(y)).magnitude()),
                            np.mean((p[:,6:]-y[:,6:])**2,axis=1)))


def summary(x):
    values = x.mean(0)
    return dict(frames=len(x),mm=float(values[0]),degrees=float(values[1]),action=float(np.sqrt(values[2])))


def paired(rows,ids):
    # Whole episodes are resampled, with paired predictions and fixed seeds.
    groups,index = np.unique(ids,return_inverse=True)
    counts = np.bincount(index)
    draw = np.random.default_rng(24).integers(len(groups),size=(3000,len(groups)))
    totals = counts[draw].sum(1,keepdims=True)
    samples = {}
    for key,x in rows.items():
        sums = np.stack([np.bincount(index,weights=v) for v in x.T],axis=1)
        vals = sums[draw].sum(1)/totals
        vals[:,2] = np.sqrt(vals[:,2])
        samples[key] = vals
    return {key:np.percentile(samples["donor"]-samples[key],[2.5,97.5],axis=0).tolist()
            for key in ("target","permuted","coarse")}


def audit(src,cache,out):
    torch.set_num_threads(2)
    report = json.loads((out/"models.json").read_text())
    if report["design"]!=digest(PLAN) or report["cache"]!=digest(cache/"index.json"):
        raise ValueError("protocol changed")
    domains,cfg = dataset(src,cache)
    manifest = json.loads((src/"manifest.json").read_text())
    results = {}
    groups = {}
    for i,(m,data) in enumerate(zip(manifest,domains)):
        name = m["name"]
        ids = torch.where((data[5]==2)&data[4])[0]
        val = torch.where((data[5]==1)&data[4])[0]
        y = data[3][ids].numpy()
        with np.load(src/name/"signals.npz",allow_pickle=False) as f:
            labels = f["episode"][ids.numpy()]
            first = f["state"][0]
        details,errors_by_arm,outputs = {},{},{}
        setting = report["domains"][name]
        if cfg[name]!={k:v for k,v in setting.items() if k!="selected"}:
            raise ValueError("normalization mismatch")
        costs = {}
        for arm in SPEC["arms"]:
            scores,individual = [],[]
            costs[arm] = 0
            for seed in SPEC["seeds"]:
                key = f"{i}-{seed}-{arm}.npz"
                net = load_model(out/key,report["weights"][key])
                diff = predict(net,data,val,arm=="coarse")-data[3][val]
                cost = float(diff[:,:6].square().mean()+diff[:,6:].square().mean())
                costs[arm] += cost
                item, = [r for r in report["runs"] if r["file"]==key]
                np.testing.assert_allclose(item["validation"],cost,atol=1e-6)
                pred = predict(net,data,ids,arm=="coarse").numpy()
                individual.append(pred)
                scores.append(errors(pred,y))
            outputs[arm] = np.stack(individual).mean(0)
            errors_by_arm[arm] = np.stack(scores).mean(0)
            details[arm] = [summary(v) for v in scores]
        selected = min(("target","donor"),key=costs.get)
        if setting["selected"]!=[f"{i}-{s}-{selected}.npz" for s in SPEC["seeds"]]:
            raise ValueError("not validation-selected")
        model = Forecast(name,out)
        rgb = np.stack([np.load(cache/(name+str(j)+"-first.npy")) for j in (0,1)])
        # Compare raw RGB and original state path against cached inference.
        text = m["episodes"][0]["instruction"]
        if text and m["episodes"][0]["split"] in ("train","validation","test"):
            sample = model.predict(rgb,text,first)
            ref = torch.stack([n(*inputs(data,torch.tensor([0]))) for n in model.models]).mean(0).detach().numpy()[0]
            np.testing.assert_allclose(sample["body_delta"],ref[:6]*SCALE,atol=1e-5)
            np.testing.assert_allclose(sample["action"],ref[6:]*setting["action_std"]+setting["action_mean"],atol=1e-5)
        metrics = {k:summary(v) for k,v in errors_by_arm.items()}
        current = errors(outputs[selected],y)
        modes = {"selected":current,"stationary":errors(np.zeros_like(y),y)}
        for variant in ("vision","text"):
            p = torch.stack([predict(net,data,ids,ablate=variant) for net in model.models]).mean(0)
            modes["no_"+variant] = errors(p.numpy(),y)
        for k,v in {**errors_by_arm,**modes}.items():
            groups.setdefault(k,[]).append(v)
            groups.setdefault("novel_"+k,[]).append(v[data[6][ids].numpy()])
        results[name] = dict(episodes=len(np.unique(labels)),selected=selected,arms=metrics,seeds=details,
            donor_minus_control_95=paired(errors_by_arm,labels),inference={k:summary(v) for k,v in modes.items()})
        print(name,selected,flush=True)
    aggregate = {k:summary(np.concatenate(v)) for k,v in groups.items()}
    final = dict(models=digest(out/"models.json"),domains=results,aggregate=aggregate)
    (out/"evaluation.json").write_text(json.dumps(final,indent=2,allow_nan=False))


if __name__=="__main__":
    audit(*map(Path,sys.argv[1:]))
