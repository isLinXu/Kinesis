"""Distill option boundaries and wrist yaw from recorded Panda trajectories."""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rua.interaction_data import read
from rua.direct_vla import DATA,pixels,tokens
from rua.multitask import COLORS
from rua.vla_geometry import COLORS as RGB


def direction(xy):
    x,y = (xy-xy.mean(0)).T
    return .5*np.arctan2(-2*(x*y).mean(),(y*y-x*x).mean())


def extract(a):
    stage = a["stage"]
    stops = np.flatnonzero(np.r_[stage[1:]!=stage[:-1],True])
    data, angles = [],[]
    for start,end in zip([0,*list(stops[:-1]+1)],stops):
        if a["failed"][start:end+1].any():
            continue
        tag = stage[start]
        if tag==0:
            fid = a["frame"][start]
            pts = pixels(a["rgb"][fid],a["depth"][fid])
            c = tokens(str(a["language"][start]))[0]
            mask = np.linalg.norm(pts[:,:3]-np.array(RGB[COLORS[c]])/255,axis=1)<.15
            if mask.sum()>=10:
                rot = a["rotation"][start]
                angles.append((direction(pts[mask,3:5]),np.arctan2(rot[1,1],rot[0,1])))
        for i in range(start,end+1):
            d = np.linalg.norm(a["after"][i]-a["state"][i,-3:])
            data.append((tag,d,i-start+1,i==end))
    return data,angles


def fit(rows):
    # Per-state binary decision stumps. Choose distance or elapsed samples on training data.
    rules = []
    for tag in range(10):
        a = rows[rows[:,0]==tag]
        best = None
        for feature,values in [(1,-a[:,1]),(2,a[:,2])]:
            y = a[:,3].astype(bool)
            ix = np.argsort(values)
            tp = np.cumsum(y[ix][::-1])[::-1]
            f = 2*tp/(y.sum()+np.arange(len(a),0,-1))
            f[np.r_[False,np.diff(values[ix])==0]] = -1
            i = int(f.argmax())
            threshold = (values[ix[i]]+values[ix[max(0,i-1)]])/2
            if best is None or f[i]>best[0]:
                best = float(f[i]),feature,float(threshold)
        rules.append(best)
    return rules


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    splits = {k:([],[]) for k in ("train","validation","test")}
    for r in json.loads((DATA/"corpus/manifest.json").read_text())["episodes"]:
        if r["success"]:
            for dest,part in zip(splits[r["split"]],extract(read(DATA/"corpus"/r["file"]))):
                dest.extend(part)
    data,angles = map(np.asarray,splits["train"])
    rules = fit(data)
    slope = float(angles[:,0]@angles[:,1]/(angles[:,0]@angles[:,0]))
    report = {}
    for split,(rows,yaw) in splits.items():
        a = np.array(yaw)
        yes = np.array([(t if rules[tag][1]==2 else -d)>=rules[tag][2] for tag,d,t,_ in rows])
        target = np.array([r[-1] for r in rows])
        report[split] = dict(steps=len(rows),transitions=int(target.sum()),
            transition_f1=float(2*(yes&target).sum()/(yes.sum()+target.sum())),
            yaw_mae_deg=float(np.rad2deg(abs(a[:,0]*slope-a[:,1])).mean()))
    (out/"events.json").write_text(json.dumps(dict(rules=rules,yaw_scale=slope,metrics=report),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
