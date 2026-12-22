"""Causal matching for recorded streams that already share a monotonic clock."""
import numpy as np


def align(rgb_ns,depth_ns,state_ns,action_ns,*,max_age_ns=20_000_000,max_skew_ns=5_000_000):
    """Return [rgb,depth,state,action] indices. No reuse or future observations."""
    streams = []
    for values in (rgb_ns,depth_ns,state_ns,action_ns):
        x = np.asarray(values)
        if (x.ndim!=1 or not len(x) or x.dtype.kind not in "iu" or (x<0).any()
                or (x>np.iinfo(np.int64).max).any() or (x[1:]<=x[:-1]).any()):
            raise ValueError("expected strictly increasing nanosecond timestamps")
        streams.append(x.astype(np.int64))
    if any(type(v)!=int or v<0 for v in (max_age_ns,max_skew_ns)):
        raise ValueError("invalid timestamp tolerance")
    rows = []
    for i,t in enumerate(streams[-1]):
        ids = [int(np.searchsorted(x,t,side="right"))-1 for x in streams[:3]]
        if min(ids)<0 or (rows and any(a<=b for a,b in zip(ids,rows[-1]))):
            continue
        rgb,depth,state = [x[j] for x,j in zip(streams,ids)]
        if t-min(rgb,depth,state)<=max_age_ns and abs(rgb-depth)<=max_skew_ns:
            rows.append([*ids,i])
    return np.asarray(rows,dtype=np.int64).reshape(-1,4)
