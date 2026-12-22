"""Causal grasp history for one manipulation attempt. Distances in metres."""
from collections import deque
import numpy as np


class Grasp:
    def __init__(self):
        self.history = deque(maxlen=5)
        self.anchor = None
        self.good = self.bad = self.drift = 0
        self.state = "unverified"

    def observe(self,x,lifting,progressive=True):
        width,_,grip,support,gap = x[:5]
        previous = self.history[0] if self.history else (width,gap)
        self.history.append((width,gap))
        loaded = .005<width<.056 or (grip>.65 and width<.056)
        self.good = self.good+1 if loaded else 0
        if self.anchor is None and self.good>=2:
            self.anchor = (width,gap)
        base,initial = self.anchor or (width,gap)
        opening = width-base
        spread = gap-initial
        trend = width-previous[0]
        if self.anchor is None:
            self.state = "empty" if width<.005 and grip<.2 else "unverified"
        else:
            loss = (opening>.018 and (grip<.55 or opening>.026 or spread>.022)
                    or width<.004 and base>.009 and grip<.2 and spread>.018)
            sliding = (len(self.history)>=3 and
                       (trend>.004 and opening>.005 or
                        gap-previous[1]>.012 and spread>.014 and grip<.38 and abs(opening)>.002))
            self.bad = self.bad+1 if loss else 0
            self.drift = self.drift+1 if sliding else 0
            self.state = ("lost" if self.bad>=2 else
                          "sliding" if progressive and self.drift>=2 else "held")
        return np.r_[x[:12],float(lifting),opening,spread,trend]


SCALE = np.array([.02,.02,.5,.5,.09,.015,.25,.2,.4,.5,1.,1.,.65,.02,.04,.015])


def gain(table,x):
    states,returns = table
    if not len(returns):
        return 0.,1.,0.
    dist = np.sum(((states-x)/SCALE)**2,axis=1)
    idx = np.argsort(dist)[:12]
    w = np.exp(-.22*dist[idx])
    mass = w.sum()
    y = returns[idx]
    value = w@y/(mass+.25)
    sigma = np.sqrt(w@((y-value)**2)+.04)/(mass+.25)
    return float(value),float(sigma),float(mass)


def approve(value,sigma,mass):
    # Avoid vetoing a confirmed loss when local training coverage is sparse.
    return mass<.6 or value+.5*sigma>=-.025
