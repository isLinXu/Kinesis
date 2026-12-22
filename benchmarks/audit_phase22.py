"""Independent inference from archived paired frames and raw native feedback."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase22 import domain,tensors,simulation,digest,evaluate,DATA
from rua.unified_vla import Inference


def audit(root,out):
    torch.set_num_threads(1)
    policy = Inference(out)
    report = json.loads((out/"fit.json").read_text())
    if digest(root/"manifest.json")!=report["real"] or digest(DATA/"corpus/manifest.json")!=report["sim"]:
        raise ValueError("source mismatch")
    selected = min((r for r in report["runs"] if r["transfer"]),key=lambda r:min(r["validation"]))
    if selected["seed"]!=report["deployment_seed"]:
        raise ValueError("wrong validation selection")
    summary = {}
    for i,meta in enumerate(json.loads((root/"manifest.json").read_text())):
        name = meta["name"]
        data,stats = domain(root,meta,i)
        data = list(data)
        data[2] = np.pad(data[2],((0,0),(0,13)))
        data = tensors(data)
        indices = torch.where(data[6]==2)[0]
        metrics = evaluate(policy.model,data,indices)
        for k,v in metrics.items():
            np.testing.assert_allclose(v,selected["domains"][name][k],rtol=1e-5,atol=1e-6)
        frames = np.load(root/name/"rgb.npy",mmap_mode="r")
        with np.load(root/name/"signals.npz",allow_pickle=False) as f:
            states = f["state"]
        if policy.stats[name]!=dict(stats,index=i,dim=states.shape[1]):
            raise ValueError("normalization mismatch")
        total = 0
        for r in meta["episodes"]:
            if r["split"]!="test":
                continue
            for t in (r["start"],r["end"]-1):
                res = policy.predict(name,frames[:,t],r["instruction"],states[t],
                                     None if t==r["start"] else states[t-1])
                with torch.inference_mode():
                    cmd,stop = policy.model(*(x[t:t+1] for x in data[:4]))
                ref = cmd[0].numpy()*stats["action_std"]+stats["action_mean"]
                np.testing.assert_allclose(ref,res["action"],atol=1e-6)
                np.testing.assert_allclose(float(stop.sigmoid()[0]),res["end_score"],atol=1e-6)
                if res["motion_authorized"]:
                    raise ValueError("expected offline prediction")
                total += 1
        summary[name] = dict(test_frames=len(indices),boundaries=total)
    sim,norm = simulation()
    sim = tensors(sim)
    if policy.stats["panda_sim"]!=norm:
        raise ValueError("simulation normalization mismatch")
    test = torch.where(sim[6]==2)[0]
    for k,v in evaluate(policy.model,sim,test).items():
        np.testing.assert_allclose(v,selected["sim"][k],rtol=1e-5,atol=1e-6)
    (out/"audit.json").write_text(json.dumps(dict(checkpoint=policy.checkpoint,
        domains=summary,sim_test_frames=len(test)),indent=2))


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
