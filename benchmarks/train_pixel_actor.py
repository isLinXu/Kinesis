"""Backpropagate continuous action loss through text-to-pixel attention."""
import sys
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.offline_policy import DATA
from rua.pixel_actor import features, predict
from rua.visual_scene import VLAPanda, FoundationPanda
from rua.vla_geometry import COLORS
from rua.reconstruction import scan


def fit(demos):
    import torch
    torch.set_num_threads(1)
    batches = []
    colors = np.array(list(COLORS.values()))/255.
    for d in demos:
        if not d["success"] or d["fault"]:
            continue
        rgb,count,xy = features(VLAPanda(d["seed"]).rgbd())
        mask = (rgb==colors[list(COLORS).index(d["plan"][0]["action"]["color"])]).all(1)
        distractor = (rgb[:,None]==colors).all(2).any(1)&~mask
        if mask.sum()!=1 or distractor.sum()!=1:
            raise ValueError("invalid recoloring")
        steps = [s for s in d["steps"] if s[0]=="approach"]
        pos = [[0,-.02,.3]]+[s[2] for s in steps[:-1]]
        labels = [s[3][:3] for s in steps]
        frames,ids = [],[]
        for i,color in enumerate(colors):
            for j,other in enumerate(colors):
                if j!=i:
                    frame = rgb.copy()
                    frame[mask],frame[distractor] = color,other
                    frames.append(frame)
                    ids.append(i)
        batches.append((ids,*[torch.tensor(np.asarray(v),dtype=torch.float64) for v in
                              (frames,count,xy,pos,labels)]))
    # No target pixel, position or waypoint labels enter the loss.
    queries = torch.full((4,3),.5,dtype=torch.float64,requires_grad=True)
    height = torch.tensor(.27,dtype=torch.float64,requires_grad=True)
    gain = torch.tensor(.7,dtype=torch.float64,requires_grad=True)
    opt = torch.optim.Adam([dict(params=[queries,gain],lr=.012),dict(params=[height],lr=.001)])
    for epoch in range(400):
        scale = min(60.,8.+epoch*.3)
        loss = 0
        for ids,rgb,count,xy,pos,labels in batches:
            score = count-scale*((queries[ids,None]-rgb)**2).sum(-1)
            target = torch.cat([score.softmax(-1)@xy,height.expand(len(ids),1)],1)
            diff = target[:,None]-pos
            cmd = diff*torch.minimum(gain,.017/diff.norm(dim=-1,keepdim=True).clamp_min(1e-9))
            loss = loss+((cmd-labels)*1000).square().sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dict(queries=queries.detach().tolist(),height=height.item(),gain=gain.item(),
                scale=scale,train_rmse_mm=(loss.item()/len(batches))**.5)


def evaluate(model,records):
    results = []
    for e,i in zip(records,[0,1,0,1]):
        env = FoundationPanda(e["seed"])
        cmd = predict(model,features(env.rgbd()),e["prompt"],np.array([0.,-.02,.3]))
        target = scan(env)[i]["xy"]
        delta = np.r_[target,.24]-[0.,-.02,.3]
        error = np.linalg.norm(cmd-.017*delta/np.linalg.norm(delta))
        results.append(dict(seed=e["seed"],first_action_error_mm=round(1000*error,4)))
    return results


if __name__=="__main__":
    model = fit(json.loads(Path(sys.argv[1]).read_text()))
    print(model,flush=True)
    print(evaluate(model,json.loads((DATA/"ground.json").read_text())),flush=True)
    with open(sys.argv[2],"x") as out:
        json.dump(model,out,indent=2,allow_nan=False)
