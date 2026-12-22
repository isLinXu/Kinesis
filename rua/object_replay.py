"""Append-only, memory-mapped 40 ms transitions. One row contains a joint four-body state."""
from pathlib import Path
import os
import tempfile
import numpy as np


class ReplayStore:
    # x,y,z,vx,vy,vz,half-width,half-height,next x,y,z
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(exist_ok=True, parents=True)

    def append(self, seed, data):
        if type(seed) is not int or not 0<=seed<1000000:
            raise ValueError("Invalid rollout key")
        data = np.asarray(data,dtype=np.float32)
        if data.ndim!=3 or data.shape[1:]!=(4,11) or not len(data) or not np.isfinite(data).all():
            raise ValueError("Invalid object transitions")
        dest = self.root/f"{seed:06d}.npy"
        with tempfile.NamedTemporaryFile(dir=self.root) as f:
            np.save(f,data,allow_pickle=False)
            f.flush()
            os.link(f.name,dest)

    def shards(self, split):
        for p in sorted(self.root.glob("*.npy")):
            seed = int(p.stem)
            role = {8:"calibration",9:"test"}.get(seed%10,"train")
            if role==split:
                yield seed,np.load(p,mmap_mode="r",allow_pickle=False)

    def batches(self, split, batch=512):
        if split not in ("train","calibration","test") or batch<1:
            raise ValueError("Invalid replay partition")
        for seed, data in self.shards(split):
            for i in range(0,len(data),batch):
                yield seed,data[i:i+batch]


class QuantileBuffer:
    """Bounded uniform sample using independent random priorities."""
    def __init__(self,seed,capacity=65536):
        if capacity<1:
            raise ValueError("Positive buffer capacity required")
        self.rng = np.random.default_rng(seed)
        self.capacity = capacity
        self.keys = np.empty(0)
        self.values = np.empty(0)

    def add(self,values):
        values = np.asarray(values,float).ravel()
        if not np.isfinite(values).all():
            raise ValueError("Invalid uncertainty residual")
        self.values = np.concatenate([self.values,values])
        self.keys = np.concatenate([self.keys,self.rng.random(len(values))])
        if len(self.keys)>self.capacity:
            keep = np.argpartition(self.keys,self.capacity-1)[:self.capacity]
            self.values,self.keys = self.values[keep],self.keys[keep]

    def quantile(self):
        if len(self.values)<32:
            raise ValueError("Insufficient calibration support")
        return float(np.quantile(self.values,.9,method="higher"))
