"""One DAgger aggregation round and bootstrap endpoint ensemble."""
import hashlib
import json
import torch
from torch.nn import functional as F
from .dataset import LIBERO_BENCH_TASKS
from .models_v3 import KinesisJEPAv3
from .protocol_v32 import ROOT, CKPT, MODEL, COLLECT, LOG
from .train_v31 import prepare
from .v31 import ControlHeads, action_loss, physical
from .v32 import Controller, dynamics_input, rotation, decode, uncertainty, contact_prior

CALIBRATION = {("libero_spatial:1", 11), ("libero_object:1", 12)}


def read(base_hash):
    train, calibration, episodes = [], [], []
    for suite, tid in LIBERO_BENCH_TASKS:
        for init, beta in COLLECT.items():
            ep = torch.load(LOG/f"{suite}_{tid}_{init}.pt", map_location="cpu", weights_only=True)
            key = (f"{suite}:{tid}", init)
            if (ep["task"],ep["init"]) != key or ep["base"] != base_hash or ep["beta"] != beta:
                raise ValueError("Mixed collection")
            rows = ep.pop("chunks")
            ep.update(windows=len(rows), teacher_chunks=sum(r["teacher"] for r in rows),
                      calibration=key in CALIBRATION)
            episodes.append(ep)
            for i,r in enumerate(rows):
                r["previous"] = rows[i-1]["touch"] if i else torch.zeros(2)
                r["phase"] = torch.tensor([float("place" in r["phases"]),
                                            float("release" in r["phases"])])
            (calibration if ep["calibration"] else train).extend(rows)
    def stack(rows):
        return {k:torch.stack([r[k] for r in rows]) for k in rows[0] if torch.is_tensor(rows[0][k])}
    return stack(train), stack(calibration), episodes


def targets(base, heads, b):
    x, prior = dynamics_input(base, heads, b["h"], b["z"], b["actions"], b["touch"])
    y = torch.cat([physical(b["p"],b["end"]),rotation(b["p"],b["end"]),b["next_touch"]],1)
    return x, prior, y


def fit(net, base, heads, b, replay):
    x, prior, y = targets(base,heads,b)
    h, labels = replay
    n = len(x)
    opt = torch.optim.AdamW(net.parameters(),lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,400,eta_min=.00008)
    bags = torch.randint(n,(len(net.world),n))
    curve = []
    for step in range(400):
        idx = torch.randint(n,(48,))
        j = torch.randint(len(h),(64,))
        # Replay without touch labels uses neutral sensor inputs.
        blank = h.new_zeros(len(j),2)
        demo,_ = net.corrected(heads,h[j],blank,blank)
        raw, phase = net.corrected(heads,b["h"][idx],b["touch"][idx],b["previous"][idx])
        imitation = action_loss(raw,b["labels"][idx]).mean() + action_loss(demo,labels[j]).mean()
        phase_loss = F.binary_cross_entropy_with_logits(phase,b["phase"][idx],pos_weight=h.new_tensor([3.,3.]))
        losses = []
        for member, bag in zip(net.world,bags):
            k = bag[torch.randint(n,(64,))]
            out = contact_prior(member(x[k]),b["touch"][k])
            pred = decode(out,prior[k])
            losses.append(F.smooth_l1_loss(pred[:,:7],y[k,:7],beta=.05)
                          + .2*F.binary_cross_entropy_with_logits(out[:,7:],y[k,7:]))
        loss = imitation + .12*phase_loss + torch.stack(losses).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if (step+1)%100==0:
            curve.append(dict(step=step+1,loss=loss.item(),imitation=imitation.item()))
            print(curve[-1],flush=True)
    return curve


@torch.no_grad()
def calibrate(net,base,heads,b):
    x, prior, y = targets(base,heads,b)
    preds = torch.stack([decode(contact_prior(m(x),b["touch"]),prior) for m in net.world])
    pred = preds.mean(0)
    sigma = uncertainty(preds)
    net.limit.copy_(sigma.quantile(.80))
    error = pred-y
    raw, _ = net.corrected(heads,b["h"],b["touch"],b["previous"])
    raw = net.anchored(heads,b["h"],raw)
    return dict(windows=len(x),p80=net.limit.item(),eef_mm=float(error[:,:3].norm(dim=1).mean()*50),
                aperture_mm=float(error[:,3].abs().mean()*80),
                touch_brier=float(error[:,7:].square().mean()),
                touch_hold_brier=float((b["touch"]-y[:,7:]).square().mean()),
                before_mae=float((b["proposal"][:,:,:6]-b["labels"][:,:,:6]).abs().mean()),
                after_mae=float((raw[:,:,:6].clamp(-1,1)-b["labels"][:,:,:6]).abs().mean()))


def main():
    torch.manual_seed(320)
    torch.set_num_threads(2)
    digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    blob = torch.load(CKPT,map_location="cpu",weights_only=True)
    base = KinesisJEPAv3(blob["domain_stats"],**blob["config"])
    heads = ControlHeads()
    for m,k in ((base,"state_dict"),(heads,"heads")):
        m.load_state_dict(blob[k])
        m.eval().requires_grad_(False)
    train,cal,episodes = read(digest)
    data = torch.load(ROOT/"jepa_lab/data/shards/sim_libero_human.pt",weights_only=False)
    x,a,*_ = prepare(base,[e for e in data["episodes"] if e["split"]=="train" and e["success"]])
    net = Controller()
    info = dict(base=digest,seed=320,episodes=episodes,train_windows=len(train["h"]),replay=len(a),
                curve=fit(net,base,heads,train,(heads.context(x),a)))
    info["calibration"] = calibrate(net.eval(),base,heads,cal)
    print(info["calibration"])
    out = json.dumps(info,indent=2,allow_nan=False)
    tmp = MODEL.with_suffix(".tmp.pt")
    torch.save(dict(version="3.2",base=digest,model=net.state_dict(),report=info),tmp)
    tmp.replace(MODEL)
    (ROOT/"benchmarks/results/v32_training.json").write_text(out+"\n")


if __name__ == "__main__":
    main()
