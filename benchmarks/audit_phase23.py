"""Rebuild held-out predictions, validate the mix and check single-frame inference."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase23 import dataset,select,predict,score,SOURCES,SCALE,digest,DATA
from rua.aligned_vla import Predictor


def motion_metrics(output,actual):
    err = (Rotation.from_rotvec(output[:,3:]).inv()*Rotation.from_rotvec(actual[:,3:])).magnitude()
    return dict(frames=len(err),translation_mm=float(np.linalg.norm(output[:,:3]-actual[:,:3],axis=1).mean()*1000),
                geodesic_deg=float(np.degrees(err).mean()))


def rotation_gain(pred,truth):
    # Prefer less rotation in case of a tie.
    return min((motion_metrics(pred*g,truth)["geodesic_deg"],g)
               for g in (0.,.25,.5,.75,1.))[1]


def audit(root,out):
    torch.set_num_threads(1)
    fit = json.loads((out/"fit.json").read_text())
    if digest(root/"manifest.json")!=fit["source"] or digest(DATA/"corpus/manifest.json")!=fit["sim"]:
        raise ValueError("corpus changed")
    real,sim,stats = dataset(root)
    policy = Predictor(out)
    meta = json.loads((root/"manifest.json").read_text())
    log = {}
    for i,name in enumerate([*SOURCES,"panda_sim"]):
        data = sim if i==4 else real
        cfg = policy.config["domains"][name]
        if {k:v for k,v in cfg.items() if k!="mix"}!=stats[name]:
            raise ValueError("normalization mismatch")
        ids = torch.where((data[6]==2)&(data[3]==i))[0]
        if i<4:
            val = torch.where((data[6]==1)&(data[3]==i))[0]
            pred = torch.stack([predict(model,data,val) for model in policy.models])
            w = select(data,val,pred[1::2].mean(0),pred[0::2].mean(0))
            ok = data[9][val]
            mixed = (pred*torch.tensor(cfg["mix"])[:,None,None]).sum(0)
            gain = rotation_gain(mixed[ok,21:].numpy()*SCALE,data[8][val][ok].numpy()*SCALE)
        else:
            w = gain = 1.
        np.testing.assert_allclose(cfg["mix"],[v*2/len(policy.models) for v in (w,1-w)]*(len(policy.models)//2))
        routed = sum(weight*predict(net,data,ids) for weight,net in zip(cfg["mix"],policy.models))
        expected = fit["simulation"] if i==4 else fit["test"][name]["routed"]
        for k,v in score(data,ids,routed).items():
            np.testing.assert_allclose(v,expected[k],atol=1e-5,rtol=1e-5)
        valid = data[9][ids]
        y = data[8][ids][valid].numpy()*SCALE
        out_motion = routed[valid,21:].numpy()*SCALE
        counts = 0
        if i<4:
            images = np.load(root/name/"rgb.npy",mmap_mode="r")
            with np.load(root/name/"signals.npz",allow_pickle=False) as f:
                states = f["state"]
            local = ids.numpy()-sum(m["frames"] for m in meta[:i])
            for r in meta[i]["episodes"]:
                if r["split"]!="test":
                    continue
                for t in (r["start"],r["end"]-1):
                    result = policy.predict(name,images[:,t],r["instruction"],states[t],
                                            None if t==r["start"] else states[t-1])
                    j = np.searchsorted(local,t)
                    if j>=len(local) or local[j]!=t:
                        raise ValueError("missing test boundary")
                    ref = routed[j].numpy()
                    np.testing.assert_allclose(ref[21:]*SCALE,result["body_delta"],atol=1e-5)
                    np.testing.assert_allclose(ref[:21].reshape(3,7)*cfg["action_std"]+cfg["action_mean"],
                                               result["action"],atol=1e-5)
                    if result["motion_authorized"]:
                        raise ValueError("offline only")
                    counts += 1
        calibrated = out_motion.copy()
        calibrated[:,3:] *= gain
        log[name] = dict(rotation_gain=gain,calibrated=motion_metrics(calibrated,y),test_frames=len(ids),boundaries=counts,transfer_weight=w,
                         measured=motion_metrics(out_motion,y),stationary=motion_metrics(np.zeros_like(y),y))
    ids = torch.where(real[6]==2)[0]
    mix = torch.tensor([policy.config["domains"][n]["mix"] for n in SOURCES])[real[3][ids]].T[:,:,None]
    full = torch.stack([predict(net,real,ids) for net in policy.models])
    silent = list(real)
    silent[1] = torch.zeros_like(real[1])
    ablation = (torch.stack([predict(net,silent,ids) for net in policy.models])*mix).sum(0)
    diagnostics = {}
    for name,mask in [("all",torch.ones(len(ids),dtype=torch.bool)),("novel",real[7][ids])]:
        # Compare equal-size ensembles using one real and one mixed model per seed.
        pairs = [score(real,ids[mask],pair[:,mask].sum(0)*len(full)/2)
                 for pair in (full*mix).split(2)]
        diagnostics[name] = dict(no_language=score(real,ids[mask],ablation[mask]),pairs=pairs)
    result = dict(checkpoint=policy.checkpoint,domains=log,diagnostics=diagnostics)
    (out/"audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
