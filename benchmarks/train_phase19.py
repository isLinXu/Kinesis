"""Train on physical simulation traces; never optimize on evaluation episodes."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.interaction_data import read
from rua.interaction_policy import Network,words,images,RGB,COLORS


REGIONS = torch.tensor([RGB[c] for c in COLORS[:3]],dtype=torch.float32)/255.


def load(root,source="mujoco"):
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["source"]!=source or source not in ("mujoco","physical_declared"):
        raise ValueError("unexpected data source")
    seen = set()
    splits = {k:[] for k in ("train","validation","test")}
    for i,row in enumerate(manifest["episodes"]):
        seed = row["seed"] if source=="mujoco" else row["session"]
        name = str(seed)+".npz" if source=="mujoco" else f"record-{i}.npz"
        if str(seed) in seen or row["file"]!=name or Path(name).name!=name or row["split"] not in splits:
            raise ValueError("duplicate session or missing data")
        seen.add(str(seed))
        a = read(root/row["file"],source)
        if (str(seed)!=a["session"].item() or a["success"].item()!=row["success"]
                or len(a["time"])!=row["steps"] or len(a["rgb"])!=row["frames"]):
            raise ValueError("manifest mismatch")
        if not row["success"]:
            continue
        mask = ~a["failed"]
        if not mask.any():
            raise ValueError("no trainable actions in successful session")
        im = images(a["rgb"],a["depth"])[a["frame"][mask]]
        lang = np.stack([words(str(t)) for t in a["language"][mask]])
        state = a["state"][mask].astype(np.float32)
        data = [im,lang,state,a["stage"][mask].astype(np.int64),a["action"][mask].astype(np.float32),
                a["held"][mask].astype(np.float32),(a["after"][mask]-state[:,:3]).astype(np.float32)]
        splits[row["split"]].append(data)
    if any(not s for s in splits.values()):
        raise ValueError("empty successful split")
    return {key:tuple(torch.from_numpy(np.concatenate(b)) for b in zip(*rows)) for key,rows in splits.items()}


@torch.no_grad()
def metrics(net,data,truth=None):
    image,language,state,stage,action,held,delta = data
    move,grip,contact,forecast = net(image,language,state,stage)
    attention,task = net.route(language,REGIONS)
    labels = language if truth is None else truth
    routing = (attention.argmax(1)==labels[:,:3].argmax(1)) & (task.argmax(1)==labels[:,3:].argmax(1))
    return dict(route_accuracy=float(routing.float().mean()),steps=len(stage),rmse_mm=float(((move-action[:,:3])*1000).square().sum(1).mean().sqrt()),
                grip_accuracy=float((grip.argmax(1)==action[:,3]+1).float().mean()),
                contact_f1=float(2*((contact>0)*held).sum()/((contact>0).sum()+held.sum()).clamp_min(1)),
                forecast_mm=float(((forecast-delta[:,:2]*1000).square().sum(1).mean()).sqrt()))


def fit(root,out,source="mujoco"):
    torch.manual_seed(19)
    torch.set_num_threads(1)
    data = load(root,source)
    net = Network()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.003)
    best = float("inf")
    train = data["train"]
    for epoch in range(40):
        for idx in torch.randperm(len(train[0])).split(256):
            im,lang,state,stage,action,held,delta = [a[idx] for a in train]
            move,grip,contact,forecast = net(im,lang,state,stage)
            attention,task = net.route(lang,REGIONS)
            loss = (F.cross_entropy(attention,lang[:,:3].argmax(1))+F.cross_entropy(task,lang[:,3:].argmax(1))
                    +((move-action[:,:3])*1000).square().mean()
                    +F.cross_entropy(grip,(action[:,3]+1).long())
                    +.12*F.binary_cross_entropy_with_logits(contact,held)
                    +.001*(forecast-1000*delta[:,:2]).square().mean())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        v = metrics(net,data["validation"])
        score = 10*(1-v["route_accuracy"])+v["rmse_mm"]+10*(1-v["grip_accuracy"])+.05*(1-v["contact_f1"])
        if score<best:
            best,selected = score,epoch+1
            weights = {k:w.detach().clone() for k,w in net.state_dict().items()}
    net.load_state_dict(weights)
    result = {k:metrics(net,v) for k,v in data.items()}
    for i,key in enumerate(["without_image","without_language"]):
        ablated = list(data["test"])
        ablated[i] = torch.zeros_like(ablated[i])
        result[key] = metrics(net,ablated,data["test"][1])
    result.update(source=source,epoch=selected,parameters=sum(p.numel() for p in net.parameters()))
    with (out/"network.npz").open("xb") as f:
        np.savez_compressed(f,**{k:w.numpy() for k,w in weights.items()})
    with (out/"fit.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(result)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--external",action="store_true")
    args = parser.parse_args()
    fit(args.root,args.out,"physical_declared" if args.external else "mujoco")
