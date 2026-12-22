"""Causal loss review. Only tracked state, proprioception and model outputs enter here."""
from collections import deque
import numpy as np
from scipy.special import expit


class Review:
    def __init__(self):
        self.frames = deque(maxlen=5)
        self.reference = None
        self.suspect = 0

    def observe(self,x,p):
        width,_,grip,_,gap = x[:5]
        if self.reference is None and (grip>.4 or .005<width<.058 or p>.58):
            self.reference = (width,gap)
        base,origin = self.reference or (width,gap)
        opening = max(width-base,x[13],x[1])
        separation = max(gap-origin,x[14])
        opened = opening>.010
        empty = base>.008 and width<.004 and grip<.24
        visual = separation>.022 and x[17]>.012
        unloaded = min(x[19:21])<.8 or grip<.2 or p<.3
        self.frames.append([opened,empty,visual,unloaded,p,opening,separation])
        h = np.array(self.frames)
        n = len(h)
        self.suspect = self.suspect+1 if (opened or empty or (visual and unloaded)) else 0
        strong = n>=2 and (np.all(h[-2:,5]>.016) or
                    (np.all(h[-2:,0]) and h[-2:,3].all()) or
                    (np.all(h[-2:,1]) and h[-2:,2].any()))
        if strong:
            stage = "separated"
        elif self.suspect>=2:
            stage = "uncertain"
        elif self.reference is None:
            stage = "acquiring"
        else:
            stage = "carrying"
        features = np.r_[x,p,h[:,:5].mean(0),h[:,5:].max(0),min(5,self.suspect)/5]
        return stage,features


def predict(model,x):
    z = np.clip((x-model["mean"])/model["scale"],-4,4)
    def layer(a,k):
        weight,bias = model["layers"][k]
        return np.asarray(weight)@a+bias
    y = layer(np.tanh(layer(z,0)),1)
    return float(y[0]+model["offset"]),float(expit(y[1]+model["shift"]))


def decision(stage,p,value,risk,arm):
    if stage=="separated" and not arm.endswith("no_override"):
        return "override"
    if p>=.32:
        return "contact"
    if not arm.endswith("no_risk") and (risk>.38 or value-.2*risk<.015):
        return "risk"
    return "recover"
