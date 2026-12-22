"""Recheck archived data and compare one-frame inference to batched evaluation."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_phase21 import digest,SOURCES
from benchmarks.train_phase21 import domain,evaluate
from rua.robot_imitation import OfflinePredictor


def audit(root,out):
    torch.set_num_threads(1)
    report = json.loads((out/"real.json").read_text())
    if digest(root/"manifest.json")!=report["source_sha256"]:
        raise ValueError("training manifest differs")
    manifest = json.loads((root/"manifest.json").read_text())
    actor = OfflinePredictor(out)
    result = []
    for i,meta in enumerate(manifest):
        name = meta["name"]
        if list(SOURCES)[i]!=name:
            raise ValueError("domain order")
        block,stats = domain(root,meta,i)
        arrays = [torch.from_numpy(v) for v in block]
        path = root/name
        images = np.load(path/"rgb.npy",mmap_mode="r")
        with np.load(path/"signals.npz",allow_pickle=False) as a:
            states = a["state"]
        if dict(stats,domain_id=i,state_dim=states.shape[1])!=actor.stats[name]:
            raise ValueError("invalid normalization")
        ix = torch.where(arrays[6]==2)[0]
        observed = evaluate(actor.model,arrays,ix)
        for k,v in observed.items():
            np.testing.assert_allclose(v,report["domains"][name][k],rtol=1e-5,atol=1e-6)
        count = 0
        for r in meta["episodes"]:
            if r["split"]!="test":
                continue
            for t in (r["start"],r["end"]-1):
                pred = actor.predict(name,images[:,t],r["instruction"],states[t],
                                     states[t-1] if t>r["start"] else None)
                with torch.no_grad():
                    cmd,stop = actor.model(*(x[t:t+1] for x in arrays[:4]))
                ref = cmd[0].numpy()*stats["action_std"]+stats["action_mean"]
                np.testing.assert_allclose(pred["action"],ref,atol=1e-6)
                np.testing.assert_allclose(pred["end_score"],stop.sigmoid()[0],atol=1e-6)
                if pred["motion_authorized"]:
                    raise ValueError("offline only")
                count += 1
        result.append(dict(name=name,paired=len(states),groups=len(set(r["group"] for r in meta["episodes"])),
                           test_frames=len(ix),boundary_checks=count,overlap=0))
    (out/"audit.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
