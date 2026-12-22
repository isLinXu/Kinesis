"""Direct 40–200 ms lift forecasts. No future measurements at inference."""
import json
from pathlib import Path

import numpy as np

from .contact_world import tactile, inputs


def design(robot,commands):
    # Each horizon sees only the candidate action prefix and the initial observation.
    z = commands[:,:,2]
    x = inputs(tactile(robot["pads"],robot["gripper"]),robot["ee_vel"],z[0])
    base = np.broadcast_to(x,(5,*x.shape))
    return np.concatenate([base,(z/.014)[:,:,None],
        (np.cumsum(z,axis=0)/.07)[:,:,None]],axis=2)


def samples(pairs):
    for pair in pairs:
        for trial in pair:
            steps = [s for s in trial["trace"] if s["stage"]=="lift"]
            for i,s in enumerate(steps):
                window = steps[i:i+5]
                robot = dict(pads=s["pads"],gripper=s["grip"],ee_vel=s["vel"])
                commands = [a["cmd"] for a in window]
                x = design(robot,np.array(commands+[commands[-1]]*(5-len(commands)))[:,None,:])[:,0]
                target = np.array([[a["delta"][2]-a["tcp"][2],a["force"]] for a in window])
                target[:,0] = np.cumsum(target[:,0])
                yield x,target,sum(p[0] for p in s["pads"]),not window[-1]["after"],i==0


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))


class LiftHorizon:
    def __init__(self,coeff,risk,skill):
        self.coeff = np.asarray(coeff,float)
        self.risk = np.asarray(risk,float)
        if (self.coeff.shape!=(5,19,2) or self.risk.shape!=(17,)
                or not np.isfinite(self.coeff).all() or not np.isfinite(self.risk).all()
                or np.max(abs(self.coeff))>200 or np.max(abs(self.risk))>100
                or skill["limit"] not in (.007,.014) or type(skill["replans"]) is not int
                or skill["replans"] not in (0,1)):
            raise ValueError("Invalid lift horizon")
        self.skill = skill

    def choose(self,robot):
        commands = np.zeros((5,2,3))
        commands[:,:,2] = [.014,.007]
        _,_,loss = self.predict(robot,commands)
        limit = self.skill["limit"]
        if abs(loss[0]-loss[1])>.04:
            limit = (.014,.007)[int(loss.argmin())]
        return dict(limit=limit,normal=float(loss[0]),gentle=float(loss[1]))

    def predict(self,robot,commands):
        x = design(robot,commands)
        y = np.einsum("tni,tij->tnj",x,self.coeff)
        return np.clip(y[:,:,0],-.012,.012),np.clip(y[:,:,1],0,60),sigmoid(x[0,:,:17]@self.risk)

    def save(self,path):
        with Path(path).open("x") as f:
            json.dump(dict(schema="lift5-v1",coeff=self.coeff.tolist(),risk=self.risk.tolist(),
                           skill=self.skill),f,allow_nan=False)

    @classmethod
    def load(cls,path):
        d = json.loads(Path(path).read_text())
        if d["schema"]!="lift5-v1":
            raise ValueError("Wrong lift horizon")
        return cls(d["coeff"],d["risk"],d["skill"])


def fit(pairs,skill):
    data = list(samples(pairs))
    coeff = []
    for h in range(5):
        x,y = map(np.asarray,zip(*[(x[h],y[h]) for x,y,*_ in data if len(y)>h]))
        coeff.append(np.linalg.solve(x.T@x+.2*np.eye(19),x.T@y))
    # Include early terminations as positives. Exclude right-censored windows.
    X,Y = map(np.asarray,zip(*[(x[0,:17],fail) for x,y,_,fail,_ in data if len(y)==5 or fail]))
    w = np.zeros(17)
    ridge = np.diag([.001]+[2.]*16)
    for _ in range(24):
        p = sigmoid(X@w)
        w -= np.linalg.solve((X.T*(p*(1-p)))@X+ridge,X.T@(p-Y)+ridge@w)
    return LiftHorizon(coeff,w,skill)
