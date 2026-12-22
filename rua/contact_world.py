"""Paired lift outcomes and pad-conditioned dynamics, simulation only."""
import json
from pathlib import Path

import numpy as np


def tactile(pads,opening):
    (left,a),(right,b) = np.asarray(pads,float)
    total = left+right
    return np.array([1.,(total-16)/5,abs(left-right)/4,(a+b)/8,
                     abs(a-b)/4,(a+b)/max(total,.5), (opening-.6)*5])


def inputs(touch,vel,dz):
    """Use only pre-action measurements and the proposed vertical command."""
    z = np.atleast_1d(dz)/.014
    v = float(vel[2])/.3
    x = np.tile(np.clip(touch,-4,4),(len(z),1))
    return np.column_stack([x,z,z*z,np.full(len(z),v),z-v,z[:,None]*x[:,1:]])


class ContactModel:
    def __init__(self,coeff,records):
        self.coeff = np.asarray(coeff,float)
        self.records = records
        self.context = np.array([r["context"] for r in records],float)
        self.loss = np.array([r["failed"] for r in records],float)
        keys = [r["seed"] for r in records]
        if (self.coeff.shape!=(17,2) or not np.isfinite(self.coeff).all()
                or abs(self.coeff).max()>100 or len(keys)!=len(set(keys))
                or any(type(k) is not int or not 0<=k<1000000 for k in keys)
                or len(keys)<24 or self.context.shape!=(len(keys),7)
                or not np.isfinite(self.context).all() or self.loss.shape!=(len(keys),2)
                or not np.isin(self.loss,[0.,1.]).all()):
            raise ValueError("Invalid contact model")

    def choose(self,robot):
        context = tactile(robot["pads"],robot["gripper"])
        distance = np.linalg.norm((self.context-context)*[0,.5,.5,1.,.5,4,1],axis=1)
        idx = np.argsort(distance,kind="stable")[:24]
        w = 1/(.12+distance[idx])
        risk = (1+w@self.loss[idx])/(2+w.sum())
        # A slower lift has a time penalty. Use it only for supported improvements.
        slow = bool(distance[idx[0]]<1. and risk[0]-risk[1]>.04)
        return dict(limit=.007 if slow else .014,normal=float(risk[0]),gentle=float(risk[1]),
                    neighbors=[self.records[int(j)]["seed"] for j in idx if self.loss[j].any()])

    def alternative(self,choice):
        # Retrieve paired evidence of actual rescues, not only a lower population mean.
        failed = int(choice["limit"]==.007)
        other = 1-failed
        witnesses = [r["seed"] for r in self.records if r["seed"] in choice["neighbors"]
                     and r["failed"][failed] and not r["failed"][other]]
        if not witnesses:
            return None
        return dict(limit=(.014,.007)[other],witnesses=witnesses)

    def forecast(self,robot,commands):
        x = inputs(tactile(robot["pads"],robot["gripper"]),robot["ee_vel"],commands[:,2])
        y = x@self.coeff
        return np.clip(y[:,0],-.005,.005),np.clip(y[:,1],0,60)

    def save(self,path):
        with Path(path).open("x") as f:
            json.dump(dict(schema="dense6-lift-40ms-v1",coeff=self.coeff.tolist(),
                           records=self.records),f,allow_nan=False)

    @classmethod
    def load(cls,path):
        d = json.loads(Path(path).read_text())
        if d["schema"]!="dense6-lift-40ms-v1":
            raise ValueError("Wrong contact model")
        return cls(d["coeff"],d["records"])


def dataset(pairs):
    records,x,y = [],[],[]
    for a,b in pairs:
        if (a["seed"]!=b["seed"] or a["target"]!=b["target"] or
                (a["speed"],b["speed"])!=(.014,.007)):
            raise ValueError("Unpaired interventions")
        launches = []
        for r in (a,b):
            steps = [s for s in r["trace"] if s["stage"]=="lift"]
            if not steps:
                break
            launches.append(tactile(steps[0]["pads"],steps[0]["grip"]))
            for s in steps:
                x.append(inputs(tactile(s["pads"],s["grip"]),s["vel"],s["cmd"][2])[0])
                y.append([s["delta"][2]-s["tcp"][2],s["force"]])
        if len(launches)==2:
            if not np.allclose(*launches,atol=1e-4):
                raise ValueError("Different pre-lift states")
            records.append(dict(seed=a["seed"],context=launches[0].tolist(),
                                failed=[not a["success"],not b["success"]]))
    return records,np.asarray(x),np.asarray(y)


def train(pairs):
    records,x,y = dataset(pairs)
    return ContactModel(np.linalg.solve(x.T@x+np.eye(x.shape[1])*.2,x.T@y),records)
