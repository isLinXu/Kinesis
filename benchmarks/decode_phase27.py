"""Fit native adapters without retraining the shared SE(3) backbone."""
import sys
import json
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase26 import dataset
from benchmarks.demo_cache26 import digest
from rua.calibrated_decoder import Decoder,apply,fit


def evaluate(root,cache,out):
    torch.set_num_threads(1)
    path = Path(__file__).resolve().parent/"results/phase26/decoder.pt"
    bundle = torch.load(path,weights_only=True,map_location="cpu")
    norm,groups = dataset(root,cache,out,validation=True)
    if bundle["norm"]!=norm or bundle["names"]!=list(norm):
        raise ValueError("changed training normalization")
    rows = json.loads((out/"index.json").read_text())["episodes"]
    fresh = sum(r["steps"]-3 for r in rows if r.get("cohort")=="fresh")
    adapters = {}
    policy = Decoder(bundle,adapters)
    report = []
    for name,(tr,val,test) in zip(norm,groups,strict=True):
        _,_,h = policy.normalized(name,tr[:,:944])
        _,native,v = policy.normalized(name,val[:,:944])
        adapters[name] = fit(h,tr[:,-7:].numpy(),v,native,val[:,-7:].numpy())
        splits = {"test":test}
        if name=="taco_play":
            if fresh!=248 or len(test)!=868+fresh or not all(r.get("cohort")=="fresh" for r in rows[-4:]):
                raise ValueError("unexpected TACO horizon or cohort order")
            splits = {"test":test[:-fresh],"fresh":test[-fresh:]}
        for key,a in splits.items():
            _,original,h = policy.normalized(name,a[:,:944])
            pred = apply(adapters[name],h,original)
            y = a[:,-7:].numpy()
            def rmse(value):
                return float(np.sqrt(np.mean((value-y)**2)))
            report.append(dict(name=name,split=key,train=len(tr),validation=len(val),count=len(a),
                               network=rmse(original),constant=rmse(0),adapted=rmse(pred),
                               channel=np.sqrt(np.mean((pred-y)**2,axis=0)).tolist()))
    (out/"adapters.json").write_text(json.dumps(dict(base=digest(path),adapters=adapters),allow_nan=False))
    (out/"commands.json").write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    evaluate(*map(Path,sys.argv[1:]))
