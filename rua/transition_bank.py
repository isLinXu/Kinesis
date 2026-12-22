"""Incremental ridge calibration for the fixed JEPA TCP readout. Simulation only."""
import json
from pathlib import Path

import numpy as np


def statistics(samples):
    x = np.array([s["features"] for s in samples])
    y = np.array([s["actual"]-s["raw"] for s in samples])
    if x.shape != (len(samples),9) or y.shape != (len(samples),3):
        raise ValueError("Missing state transitions")
    return len(samples), x.T @ x, x.T @ y


class TransitionBank:
    schema = "panda4-jepa-delta-40ms-v1"

    def __init__(self):
        self.seeds = set()
        self.n = 0
        self.xx = np.zeros((9,9))
        self.xy = np.zeros((9,3))

    def add(self, seed, stats):
        n, xx, xy = stats
        xx, xy = np.asarray(xx,float), np.asarray(xy,float)
        if (type(seed) is not int or not 0<=seed<1000000 or seed in self.seeds
                or type(n) is not int or not 1<=n<=360 or xx.shape!=(9,9) or xy.shape!=(9,3)
                or not np.isfinite(xx).all() or not np.isfinite(xy).all()):
            raise ValueError("Invalid or duplicate training episode")
        self.n += n
        self.seeds.add(seed)
        self.xx += xx
        self.xy += xy

    def weights(self):
        if self.n < 128 or len(self.seeds)<2:
            raise ValueError("Insufficient support")
        w = np.linalg.solve(self.xx+np.eye(9)*.001,self.xy)
        if not np.isfinite(w).all() or abs(w).max()>5:
            raise ValueError("Unstable calibration")
        return w

    def save(self,path):
        self.weights()
        with Path(path).open("x") as f:
            json.dump(dict(schema=self.schema,n=self.n,seeds=sorted(self.seeds),
                           xx=self.xx.tolist(),xy=self.xy.tolist()),f,allow_nan=False)

    @classmethod
    def load(cls,path):
        raw = json.loads(Path(path).read_text())
        bank = cls()
        if raw["schema"] != cls.schema:
            raise ValueError("Wrong dynamics model")
        bank.xx,bank.xy = np.array(raw["xx"],float),np.array(raw["xy"],float)
        bank.seeds,bank.n = set(raw["seeds"]),raw["n"]
        if (bank.xx.shape!=(9,9) or bank.xy.shape!=(9,3) or not np.isfinite(bank.xx).all()
                or not np.isfinite(bank.xy).all() or not np.allclose(bank.xx,bank.xx.T)
                or np.linalg.eigvalsh(bank.xx).min() < -1e-8 or len(bank.seeds)!=len(raw["seeds"])
                or any(type(i) is not int or not 0<=i<1000000 for i in bank.seeds)
                or type(bank.n) is not int or not len(bank.seeds)<=bank.n<=360*len(bank.seeds)):
            raise ValueError("Invalid transition bank")
        bank.weights()
        return bank
