"""Kernel action values for paired terminal returns and measured tangential slip."""
import numpy as np
import json
from .protocol_v43 import WEIGHTS

SCALE = np.array([.02,.01,.4,.4,.06,.012,.18,.15,.3,.4,.2,1.])


def estimate(table,x,n=10):
    states,values = table
    if not len(values):
        return 0.,1.
    distance = np.sum(((states-x)/SCALE)**2,axis=1)
    select = np.argsort(distance)[:n]
    w = np.exp(-.35*distance[select])
    y = values[select]
    total = w.sum()
    # Prior shrinks unfamiliar states toward a zero improvement.
    mean = w@y/(total+.2)
    uncertainty = np.sqrt((w@((y-mean)**2)+.002)/(total+.2)**2)
    return float(mean),float(uncertainty)


def tables(records):
    return {k:(np.array([x for x,_ in rows]),np.array([v for _,v in rows])) for k,rows in records.items()}


def load43():
    return tables(json.loads(WEIGHTS.read_text())["records"])
