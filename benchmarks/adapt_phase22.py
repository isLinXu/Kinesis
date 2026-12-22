"""Hold out xArm entirely until adaptation. Fit target normalization on eight demos only."""
from pathlib import Path
import sys
import json
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.train_phase22 import simulation,tensors,step,SharedPolicy,SOURCES,domain,evaluate


def optimize(net,blocks,count,batch_size,seed):
    sampler = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(net.parameters(),lr=.0015)
    for _ in range(count):
        inputs = []
        for data,ids in blocks:
            ix = ids[torch.randint(len(ids),(batch_size,),generator=sampler)]
            inputs.append([v[ix] for v in data[:6]])
        step(net,opt,[torch.cat(v) for v in zip(*inputs)])


def block(data):
    return data,torch.where(data[6]==0)[0]


def main(root,out):
    torch.set_num_threads(2)
    manifest = json.loads((root/"manifest.json").read_text())
    if [r["name"] for r in manifest]!=list(SOURCES):
        raise ValueError("wrong domain order")
    pretrain = [block(tensors(simulation()[0]))]
    support = []
    for i,m in enumerate(manifest):
        if m["name"]=="utokyo_xarm_pick_and_place":
            support = [r["id"] for r in m["episodes"] if r["split"]=="train"][:8]
            data,_ = domain(root,m,i,support=support)
        else:
            data,_ = domain(root,m,i)
        data = list(data)
        data[2] = np.pad(data[2],((0,0),(0,13)))
        if i==1:
            target = tensors(data)
        else:
            pretrain.append(block(tensors(data)))
    test = torch.where(target[6]==2)[0]
    report = dict(target=manifest[1]["name"],support=support,train_frames=len(block(target)[1]),
                  source_ids=[int(d[3][0]) for d,_ in pretrain],runs=[])
    for seed in [22,23]:
        for transfer in (False,True):
            torch.manual_seed(seed)
            model = SharedPolicy()
            if transfer:
                optimize(model,pretrain,600,96,seed)
            optimize(model,[block(target)],120,96,seed+100)
            scores = evaluate(model,target,test)
            report["runs"].append(dict(seed=seed,transfer=transfer,**scores))
            print(seed,transfer,scores["action"],flush=True)
    out.write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]))
