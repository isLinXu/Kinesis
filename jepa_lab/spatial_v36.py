"""Dense multi-class localization with a shared RGB encoder and calibrated view fusion."""
import re
import cv2
import numpy as np
import torch
from torch import nn
from .spatial_v34 import project, unproject

NAMES = ("black bowl","plate","milk","chocolate pudding","cream cheese","alphabet soup",
         "moka pot","cookies","basket","butter","tomato sauce","wine bottle",
         "porcelain mug","white yellow mug","orange juice","salad dressing","bbq sauce","ketchup")


def noun(name):
    return re.sub(r"_\d+$","",name).replace("_"," ").replace("akita ","").replace(" box","")


def encoder():
    layers = []
    channels = 3
    for c,stride in ((24,2),(32,2),(48,1),(48,1),(48,1)):
        layers += [nn.Conv2d(channels,c,3,stride,1,bias=False),nn.BatchNorm2d(c),nn.SiLU()]
        channels = c
    return nn.Sequential(*layers,nn.Conv2d(channels,len(NAMES),1))


def peaks(scores,n=5):
    near = cv2.dilate(scores,np.ones((7,7),np.uint8))
    y,x = np.where((scores==near)&(scores>.015))
    for k in np.argsort(-scores[y,x])[:n]:
        a,b = x[k],y[k]
        yy,xx = np.mgrid[max(0,b-2):b+3,max(0,a-2):a+3]
        xx,yy = xx.clip(0,63),yy.clip(0,63)
        w = scores[yy,xx]**2
        uv = np.array([(xx*w).sum(),(yy*w).sum()])/w.sum()*4
        yield uv,float(scores[b,a])


def candidates(maps,name,cams,height):
    """Score peaks against both views on the class support plane."""
    if name not in NAMES:
        return []
    heat = maps[:,NAMES.index(name)]
    options = []
    for m,c in zip(heat,cams):
        for uv,_ in peaks(m):
            x = unproject(uv,height,c)
            if np.linalg.norm(x[:2])>.65:
                continue
            score = 0.
            for other,cam in zip(heat,cams):
                u,v = project(x,cam)/4
                if 0<=u<64 and 0<=v<64:
                    score += float(cv2.getRectSubPix(other,(1,1),(float(u),float(v)))[0,0])
            options.append((score,x))
    out = []
    for score,x in sorted(options,key=lambda o:-o[0]):
        if all(np.linalg.norm(x-y)>.046 for _,y in out):
            out.append((score,x))
    return out


def risk_features(history,dest,offset,language):
    p = np.asarray(history[-5:])
    delta = np.diff(p[:,:3],axis=0)
    widths = np.abs(p[:,7]-p[:,8])
    err = p[-1,:3]-dest
    return np.r_[np.linalg.norm(err[:2]-offset[:2]),err[2],widths[-1],np.ptp(widths),
                 np.linalg.norm(delta[-1]),np.linalg.norm(delta,axis=1).mean(),
                 np.linalg.norm(offset[:2]),offset[2],
                 float("basket" in language),float("wine" in language),float("bowl" in language)]


def probability(model,features):
    z = np.clip((features-model["mean"])/model["std"],-4,4)
    return float(1/(1+np.exp(-np.clip(z@model["weights"]+model["bias"],-30,30))))
