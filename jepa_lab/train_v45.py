"""Learn bilateral contact and recovery return, calibrate on a separate stream."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from .protocol_v45 import DATA,MINE,FOCUS,WEIGHTS,NATURAL,TARGETS
from .evidence_v45 import assess,logit
from .train_v43 import reward
from scipy.special import expit


def load45():
    return json.loads(WEIGHTS.read_text())["model"]


def collect(streams,natural=False):
    samples,events = [],[]
    excluded = 0
    for suite,ids in FOCUS.items():
        for i in ids:
            path = DATA/f"{suite}_{i}.json"
            if natural and (suite,i) not in TARGETS:
                continue
            folder = DATA/("natural" if natural else "mined")
            rows = json.loads((folder/path.name).read_text())
            original = (json.loads((folder/("source_"+path.name)).read_text())["episodes"] if natural
                        else json.loads(path.read_text())["episodes"][:-1])
            if [(r["stream"],r["sha"]) for r in rows]!=[(e["stream"],e["sha"]) for e in original]:
                raise ValueError("Training origin")
            for r in rows:
                if r["stream"] not in streams:
                    continue
                h,a = r["hold"],r["recover"]
                samples.extend((x,int(y)) for _,_,_,x,y,*_ in h["samples"])
                if a is None:
                    continue
                if a["event"]!=h["event"] or h["trigger"]!=a["trigger"]:
                    excluded += 1
                    continue
                tick,j,phase,x,held,lost,*_ = h["event"]
                events.append((x,reward(a,j)-reward(h,j),held,lost,h["trigger"] is None,r["stream"]))
    return samples,events,excluded


def fit(rows,linear=False):
    x,y = (np.array(v) for v in zip(*rows))
    mean,std = x.mean(0),x.std(0).clip(.0001)
    net = Ridge(alpha=25.) if linear else LogisticRegression(C=.3,max_iter=500)
    net.fit(np.clip((x-mean)/std,-5,5),y)
    return [mean.tolist(),std.tolist(),net.coef_.ravel().tolist(),float(np.ravel(net.intercept_)[0])]


def train():
    frames,events,n = collect(MINE[:-2])
    additional,losses,excluded = collect(NATURAL,True)
    frames.extend(additional)
    events.extend(losses)
    n += excluded
    cal,ce,m = collect([MINE[-2]])
    val,ve,k = collect([MINE[-1]])
    contact = fit(frames)
    calibration = fit([([logit(contact,np.asarray(x))],y) for x,y in cal])
    def probability(x):
        return expit(logit(calibration,np.array([logit(contact,np.asarray(x))])))
    benefit = fit([(np.r_[x,probability(x)],v) for x,v,*_ in events],True)
    uncal = [contact,calibration,benefit,0.]
    residual = [v-assess(uncal,np.asarray(x))[1] for x,v,*_ in ce]
    correction = float(np.sum(residual)/(len(residual)+10))
    model = [contact,calibration,benefit,correction]
    def stats(samples,pairs):
        y = np.array([y for x,y in samples])
        p = np.array([probability(x) for x,y in samples])
        returns = np.array([v for x,v,*_ in pairs])
        values = np.array([assess(model,np.asarray(x))[1] for x,*_ in pairs])
        return dict(frames=len(y),held=int(y.sum()),brier=float(np.mean((p-y)**2)),
                    before=float(np.mean([(expit(logit(contact,np.asarray(x)))-v)**2 for x,v in samples])),
                    pairs=len(pairs),positive=int(sum(returns>0)),
                    loaded_negative=sum(held and v<0 for _,v,held,*_ in pairs),
                    natural=sum(lost and off and (stream==500 or stream in NATURAL) for _,_,_,lost,off,stream in pairs),
                    unforced_loss=sum(lost and off for _,_,_,lost,off,_ in pairs),
                    loss=sum(lost for _,_,_,lost,*_ in pairs),
                    mse=float(np.mean((values-returns)**2)),zero=float(np.mean(returns**2)),
                    raw=float(np.mean((values-correction-returns)**2)))
    stats45 = dict(train=stats(frames,events),calibration=stats(cal,ce),validation=stats(val,ve),
                   excluded=[n,m,k],correction=correction)
    WEIGHTS.write_text(json.dumps(dict(model=model,stats=stats45),allow_nan=False))
    print(stats45)


if __name__=="__main__":
    train()
