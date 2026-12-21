"""Train a phase and object adapter on all DAgger rounds through the selected round."""
import argparse
import json
from collections import Counter
import torch
from torch.nn import functional as F
from .dataset import LIBERO_BENCH_TASKS
from .models_v3 import KinesisJEPAv3
from .protocol_v33 import ROOT, LOG, CKPT, BETA, checkpoint, digest, starts
from .v31 import ControlHeads, action_loss
from .v32 import dynamics_input, uncertainty
from .v33 import Policy, PHASES, phase_id, context

CAL = {("libero_spatial:1",16),("libero_goal:0",18),("libero_object:1",17)}


def dataset(rnd,base_hash):
    episodes,rows = [],[]
    for r in range(1,rnd+1):
        learner = digest(checkpoint(r-1)) if r>1 else base_hash
        for suite,tid in LIBERO_BENCH_TASKS:
            spec = f"{suite}:{tid}"
            for init in starts(r,spec):
                ep = torch.load(LOG/f"{suite}_{tid}_{init}.pt",map_location="cpu",weights_only=True)
                if (ep["task"],ep["init"],ep["base"],ep["learner"],ep["round"],ep["beta"]) != (
                        spec,init,base_hash,learner,r,BETA[r]):
                    raise ValueError("Mixed collection")
                samples = ep.pop("chunks")
                cal = (spec,init) in CAL
                ep.update(n=len(samples),calibration=cal,expert=sum(x["teacher"] for x in samples),
                          disruptions=sum(x["disrupted"] for x in samples))
                episodes.append(ep)
                for x in samples:
                    x["cal"] = cal
                    x["phase"] = phase_id(x["phase"])
                    rows.append(x)
    b = {k:torch.stack([r[k] for r in rows]) if torch.is_tensor(rows[0][k])
         else torch.tensor([r[k] for r in rows]) for k in rows[0] if k!="source"}
    return b,episodes


def targets(b):
    current = torch.cat([(b["pos"]-b["p"][:,:3])*10,(b["dst"]-b["pos"])*10,
                         b["travel"][:,None]*10],1)
    future = torch.cat([(b["endpos"]-b["pos"])*20,(b["endtravel"]-b["travel"])[:,None]*20,
                        b["next_touch"]],1)
    return current,future


@torch.no_grad()
def calibrate(net,x,dy,current,future,phase):
    obj,logits,_,aux = net.infer(x)
    pred = net.predict(dy,aux)
    sigma = uncertainty(pred)
    net.limits[-1] = sigma.quantile(.80)
    inferred = logits.argmax(1)
    for i in range(len(PHASES)):
        group = sigma[inferred==i]
        # Shrink rare phases toward the pooled calibration threshold.
        local = group.quantile(.80) if len(group) else net.limits[-1]
        net.limits[i] = (len(group)*local+12*net.limits[-1])/(len(group)+12)
    err = pred.mean(0)-future
    moving = future[:,:3].norm(dim=1)>.1
    return dict(n=len(x),phase_accuracy=float((inferred==phase).float().mean()),
                moving_windows=int(moving.sum()),
                moving_error_mm=float(err[moving,:3].norm(dim=1).mean()*50) if moving.any() else None,
                moving_hold_mm=float(future[moving,:3].norm(dim=1).mean()*50) if moving.any() else None,
                object_relative_mm=float((obj-current)[:,:3].norm(dim=1).mean()*100),
                destination_relative_mm=float((obj-current)[:,3:6].norm(dim=1).mean()*100),
                object_motion_mm=float(err[:,:3].norm(dim=1).mean()*50),
                persistence_mm=float(future[:,:3].norm(dim=1).mean()*50),
                contact_brier=float(err[:,4:].square().mean()),
                limits=dict(zip((*PHASES,"fixed"),net.limits.tolist())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("round",type=int,choices=(1,2))
    rnd = parser.parse_args().round
    torch.manual_seed(330+rnd)
    torch.set_num_threads(2)
    base_hash = digest(CKPT)
    b,episodes = dataset(rnd,base_hash)
    blob = torch.load(CKPT,map_location="cpu",weights_only=True)
    base = KinesisJEPAv3(blob["domain_stats"],**blob["config"])
    heads = ControlHeads()
    for m,key in ((base,"state_dict"),(heads,"heads")):
        m.load_state_dict(blob[key])
        m.eval().requires_grad_(False)
    h = b["h"]
    x = context(h,b["z"],b["p"],b["touch"],b["drawer"][:,None].float())
    dy,_ = dynamics_input(base,heads,h,b["z"],b["actions"],b["touch"])
    baseline = heads.actor(h).reshape(-1,4,7)
    current,future = targets(b)
    phase = b["phase"]
    train = torch.where(~b["cal"])[0]
    net = Policy(contact_scaling=rnd>1)
    if rnd>1:
        net.load_state_dict(torch.load(checkpoint(rnd-1),map_location="cpu",weights_only=True)["model"])
    opt = torch.optim.AdamW(net.parameters(),lr=.001 if rnd==1 else .0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,400,eta_min=.00005)
    weights = torch.bincount(phase[train],minlength=len(PHASES)).float().clamp_min(1).rsqrt()
    bags = torch.randint(len(train),(3,len(train)))
    curve = []
    for step in range(400):
        i = train[torch.randint(len(train),(64,))]
        obj,logits,res,_ = net.infer(x[i])
        imitation = action_loss(baseline[i]+res,b["labels"][i])
        weight = 1+b["drawer"][i].float()+b["disrupted"][i].float()
        loss = (weight*imitation).mean()+.02*res.square().mean()
        loss += .35*F.cross_entropy(logits,phase[i],weight=weights)
        loss += F.smooth_l1_loss(obj,current[i],beta=.15)
        for net_i,bag in zip(net.world,bags):
            j = train[bag[torch.randint(len(train),(64,))]]
            _,_,_,aux = net.infer(x[j])
            raw = net_i(torch.cat([dy[j],aux.detach()],1))
            err = F.smooth_l1_loss(raw[:,:4],future[j,:4],beta=.05,reduction="none")
            motion = 1+3*future[j,:4].norm(dim=1).clamp(max=1)
            loss += ((err.mean(1)*motion).mean()+.18*F.binary_cross_entropy_with_logits(
                raw[:,4:],future[j,4:]))/3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
        if (step+1)%100==0:
            curve.append(round(loss.item(),5))
    c = b["cal"]
    info = dict(base=base_hash,round=rnd,episodes=episodes,curve=curve,train_windows=len(train),
                train_phases=dict(Counter(PHASES[i] for i in phase[train].tolist())),
                calibration=calibrate(net.eval(),x[c],dy[c],current[c],future[c],phase[c]))
    out = json.dumps(info,indent=2,allow_nan=False)
    path = checkpoint(rnd)
    tmp = path.with_suffix(".tmp.pt")
    torch.save(dict(round=rnd,base=base_hash,model=net.state_dict(),report=info),tmp)
    tmp.replace(path)
    (ROOT/f"benchmarks/results/v33_round{rnd}.json").write_text(out+"\n")
    print(info["train_phases"],info["calibration"])


if __name__=="__main__":
    main()
