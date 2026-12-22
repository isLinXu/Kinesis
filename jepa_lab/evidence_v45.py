"""Pre-action observations and calibrated contact / intervention estimates."""
from collections import deque
import numpy as np
from scipy.special import expit
from .contact_v42 import predict
from .v44 import Lifecycle
from .v41 import ReviewServo


def logit(model,x):
    mean,scale,w,b = model
    return float(np.clip((x-mean)/scale,-5,5)@w+b)


def assess(model,x):
    contact,calibration,benefit,correction = model
    p = expit(logit(calibration,np.array([logit(contact,x)])))
    value = logit(benefit,np.r_[x,p])
    return float(p),float(value+correction)


class Evidence(Lifecycle):
    def __init__(self,*args,tips45,**kw):
        super().__init__(*args,mode="physical_skills",**kw)
        self.variant = "no_recovery"
        self.tips45 = tips45
        self.window = deque(maxlen=6)
        self.last_load = np.zeros(4)
        self.anchor45 = None
        self.sample45 = None
        self.candidate = False
        self.streak = 0

    def retry(self):
        if self.phase=="carry":
            return False
        return super().retry()

    def infer(self,p):
        x = ReviewServo.infer(self,p)
        if self.phase=="carry":
            self.loss_ticks = 0
        return x

    def control(self,p,images,dual):
        phase,j = self.phase,self.slot
        transport = phase in ("lift","carry") and self.ops[j] in ("in","on")
        self.sample45 = None
        self.candidate = False
        if not transport:
            self.window.clear()
            self.anchor45 = None
            self.streak = 0
        else:
            x = self.observe43(p)
            width,gap = x[0],x[4]
            if self.anchor45 is None and .005<width<.058:
                self.anchor45 = (width,gap)
            w,g = self.anchor45 or (width,gap)
            self.window.append((width,gap,p[:3].copy(),self.tracks[j].pos.copy()))
            old,dist,hand,obj = self.window[0]
            relative = (p[:3]-hand)-(self.tracks[j].pos-obj)
            self.sample45 = np.r_[x,float(phase=="lift"),width-w,gap-g,width-old,
                                  gap-dist,np.linalg.norm(relative),relative[2],
                                  np.log1p(self.last_load[:2]),self.last_load[2:]]
            suspect = (width-w>.009 or (w-width>.005 and width<.006) or
                       (gap-g>.022 and x[2]<.45) or (width<.004 and x[2]<.12))
            self.streak = self.streak+1 if suspect else 0
        a = super().control(p,images,dual)
        if self.phase in ("lift","carry"):
            self.last_load = predict(self.tips45,self.input41,a)[:4].numpy()
            self.candidate = bool(transport and self.slot==j and not self.attempts and self.allowed(80))
        return a
