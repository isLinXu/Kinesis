"""Fit training-only RGB registration templates and kernel ridge pose heads."""
import json
import numpy as np
import torch
from .protocol_v34 import TRAIN,DEV,DATA,BANK,ROOT
from .spatial_v34 import fit_slot,fit_anchor,fit_source,frame,predict,errors


def pack(x):
    if isinstance(x,dict):
        return {k:pack(v) for k,v in x.items()}
    if isinstance(x,list):
        return [pack(v) for v in x]
    return torch.from_numpy(x.copy()) if isinstance(x,np.ndarray) else x


def main():
    base = torch.load(DATA,weights_only=False)
    aug = torch.load(DATA.with_name("v34_aug.pt"),weights_only=False)
    bank,report = {},{}
    for language,scene in base.items():
        camera = scene["camera"]
        slots = []
        for j,extra in enumerate(aug[language]):
            rows = [dict(rgb=r["rgb"],init=r["init"],label=r["labels"][j]) for r in scene["samples"]]
            if any(r["init"] not in TRAIN+DEV for r in rows+extra):
                raise ValueError("Forbidden source state")
            train = [r for r in rows if r["init"] in TRAIN]
            combined = train+[r for r in extra if r["init"] in TRAIN]
            labels = [r["label"] for r in train]
            slot = dict(drawer=labels[0]["drawer"],static=fit_slot(train,camera),
                        dynamic=fit_slot(combined,camera),
                        rot=frame(np.mean([s["rot"] for s in labels],0)),
                        grasp_offset=np.mean([s["grasp"]-s["center"] for s in labels],0),
                        source=fit_source(train,camera),destination=fit_anchor(train,camera,"dest"))
            slots.append(slot)
            for mode in ("coarse","fine","dynamic"):
                for row in extra if mode=="dynamic" else rows:
                    if row["init"] in DEV:
                        y = predict(row["rgb"].numpy(),slot,camera,mode)
                        report.setdefault(mode,[]).append(errors(y,row["label"]))
        bank[language] = dict(slots=slots,camera=camera)
    stats = {k:dict(n=len(v),**{f:float(np.mean([r[f] for r in v])) for f in v[0]})
             for k,v in report.items()}
    print(stats)
    torch.save(pack(bank),BANK)
    (ROOT/"benchmarks/results/v34_dev.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
