"""Metric cavity priors in the estimated approach frame, in metres."""
import numpy as np
from .spatial_v34 import project


class Cavity:
    def __init__(self,source,target,microwave):
        forward = np.r_[target[:2]-source[:2],0.]
        forward = forward/max(1e-6,np.linalg.norm(forward)) if np.linalg.norm(forward)>.01 else np.array([0.,1.,0.])
        self.axes = np.stack([np.cross(forward,[0.,0.,1.]),forward,[0.,0.,1.]])
        self.target = target.copy()
        self.half = np.array([.14,.145,.11] if microwave else [.13,.135,.083])
        self.object_half = np.array([.04,.04,.052] if microwave else [.055,.055,.033])

    def local(self,point):
        return self.axes@(point-self.target)

    def clearance(self,point):
        return self.half-self.object_half-np.abs(self.local(point))

    def correction(self,point):
        lateral,depth,height = self.local(point)
        narrow = abs(lateral)>.055 or abs(height)>.05
        advance = 0. if narrow else np.clip(-depth*.9,0.,.13)
        return self.axes.T@np.array([np.clip(-lateral*3,-.12,.12),advance,np.clip(-height*2,-.08,.08)])


def burner(frames,cameras,point):
    """Check the red hotplate indicator in a projected neighbourhood."""
    if frames is None:
        return 0.
    scores = []
    for frame,camera in zip(frames,cameras):
        u,v = np.rint(project(point,camera)).astype(int)
        h,w = frame.shape[:2]
        if not (0<=u<w and 0<=v<h):
            continue
        crop = frame[max(0,v-14):v+15,max(0,u-14):u+15].astype(float)
        r,g,b = crop[...,:3].transpose(2,0,1)
        scores.append(float(((r>120)&(r>2*g)&(r>2*b)).sum())/841.)
    return max(scores,default=0.)
