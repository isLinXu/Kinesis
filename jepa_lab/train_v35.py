"""Fit per-view RGB anchors on the training prompts only."""
import numpy as np
import torch
from .protocol_v35 import FOLDER, BANK, SUITES, HOLDOUT, TRAIN, BLIND, DEV
from .spatial_v34 import fit_source,fit_anchor,fit_slot,frame,project
from .train_v34 import pack


def fit(rows,camera):
    labels = [r["label"] for r in rows]
    origin = np.mean([s["center"] for s in labels],0)
    def anchor(field):
        uv = project(np.stack([s[field] for s in labels]),camera)
        if uv.min()<14 or uv.max()>241:
            return fit_anchor(rows,camera,field)
        return fit_source(rows,camera) if field=="center" else fit_anchor(rows,camera,field)
    return dict(noun=labels[0]["noun"],op=labels[0]["op"],drawer=labels[0]["drawer"],
                static=fit_slot(rows,camera),rot=frame(np.mean([s["rot"] for s in labels],0)),
                grasp_offset=np.mean([s["grasp"]-s["center"] for s in labels],0),
                source=anchor("center"),destination=anchor("dest"),origin=origin)


def main():
    if set(TRAIN)&set((*BLIND,DEV)):
        raise ValueError("Overlapping splits")
    bank = {}
    for suite in SUITES:
        for tid in range(10):
            if tid in HOLDOUT[suite]:
                continue
            data = torch.load(FOLDER/f"{suite}_{tid}.pt",weights_only=False)
            samples = data["samples"]
            if [r["init"] for r in samples]!=list(TRAIN):
                raise ValueError("Unexpected training data")
            slots = []
            for j in range(len(samples[0]["labels"])):
                views = []
                for v,cam in enumerate(data["cameras"]):
                    rows = [dict(label=r["labels"][j],rgb=r["frames"][v]) for r in samples]
                    views.append(fit(rows,cam))
                slots.append(views)
            bank[data["language"]] = dict(cameras=data["cameras"],slots=slots)
    if len(bank)!=32:
        raise ValueError("Incomplete prompt coverage")
    tmp = BANK.with_suffix(".tmp.pt")
    torch.save(pack(bank),tmp)
    tmp.replace(BANK)
    print("Fitted",len(bank),"prompts")


if __name__=="__main__":
    main()
