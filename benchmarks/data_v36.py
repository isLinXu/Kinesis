"""Training-only physical releases. No simulator information in the input features."""
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.data_v34 import scene, image, settle, state_hash
from benchmarks.edge_v35 import safe_register
from jepa_lab import spatial_v34, v34
from jepa_lab.v34 import unpack, Servo
from jepa_lab.dataset import extract_proprio9
from jepa_lab.protocol_v36 import DATA, RELEASE, TRAIN, BANK, FOLDER, SUITES, HOLDOUT


def collect(env,state,language,bank,idx):
    env.seed(3600+idx)
    env.reset()
    env.set_init_state(state)
    obs = settle(env)
    servo = Servo(bank,language,"full")
    servo.start(image(env))
    hist = []
    # Vary clearance and release onset to sample both successful and unstable drops.
    shift = [0.,-.024,.02,-.012][idx%4]
    servo.pose["dest"] = servo.pose["dest"]+[0.,0.,shift]
    for tick in range(205):
        p = extract_proprio9(obs)
        hist.append(p.tolist())
        if servo.phase=="release" or (servo.phase=="place" and idx%3==2 and servo.age>=6):
            break
        act = servo.act(p,image(env) if servo.need_image() else None)
        obs,_,_,_ = env.step(act)
    else:
        return None
    post,trace = [],[]
    for t in range(10):
        obs,_,_,_ = env.step(np.array([0,0,0 if t<5 else .25,0,0,0,-1.]))
        trace.append(extract_proprio9(obs).tolist())
        post.append(bool(env.check_success()))
    return dict(init=TRAIN[idx],state=state_hash(state),p=hist[-5:],after=trace,
                dest=servo.initial[0]["dest"].tolist(),offset=servo.offset.tolist(),
                shift=shift,language=language,post=post)


def extra_labels(suite,tid):
    from benchmarks.official.suite_libero import _resolve_mujoco_pos
    data = torch.load(FOLDER/f"{suite}_{tid}.pt",weights_only=False)
    env,states,_ = scene(suite,tid)
    try:
        env.seed(3500)
        env.reset()
        rows = []
        for sample in data["samples"]:
            i = sample["init"]
            assert state_hash(states[i])==sample["state"]
            env.set_init_state(states[i])
            settle(env)
            labels = {}
            for name in env.env.objects_dict:
                xyz = _resolve_mujoco_pos(env.env,name)
                if xyz is not None:
                    labels[name] = np.asarray(xyz).tolist()
            rows.append(labels)
        return rows
    finally:
        env.close()


def main(suite):
    spatial_v34.register = v34.register = safe_register
    DATA.mkdir(exist_ok=True,parents=True)
    if suite=="labels":
        for s in SUITES:
            for tid in range(10):
                path = DATA/f"{s}_{tid}.json"
                if tid in HOLDOUT[s] or path.exists():
                    continue
                rows = extra_labels(s,tid)
                path.write_text(json.dumps(rows))
                print(s,tid,list(rows[0]))
        return
    scenes = unpack(torch.load(BANK,weights_only=True))
    bank = {k:dict(camera=v["cameras"][0],slots=[dict(a[0],dynamic=a[0]["static"]) for a in v["slots"]])
            for k,v in scenes.items()}
    for tid in RELEASE[suite]:
        path = DATA/f"release_{suite}_{tid}.json"
        if path.exists():
            continue
        env,states,language = scene(suite,tid)
        try:
            rows = [collect(env,states[i],language,bank,j) for j,i in enumerate(TRAIN)]
            rows = [r for r in rows if r]
            path.write_text(json.dumps(rows))
            print(suite,tid,len(rows),sum(all(r["post"][5:]) for r in rows))
        finally:
            env.close()


if __name__=="__main__":
    main(sys.argv[1])
