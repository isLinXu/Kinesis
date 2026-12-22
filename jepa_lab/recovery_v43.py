"""Pre-action observations and mutually exclusive skill interventions."""
import numpy as np
from .v41 import ReviewServo


def features(ctrl,p):
    j = ctrl.slot
    tr = ctrl.tracks[j]
    gap = np.linalg.norm(p[:3]-ctrl.offset-tr.pos)
    delta = p[:3]-ctrl.hist[-1][:3] if ctrl.hist else np.zeros(3)
    width = abs(float(p[7]-p[8]))
    dest = ctrl.initial[j]["dest"]
    return np.array([width,width-ctrl.width43 if ctrl.width43 is not None else 0.,
                     getattr(ctrl,"grip",0.),getattr(ctrl,"support",0.),min(gap,.3),
                     np.linalg.norm(delta),np.linalg.norm(p[:2]-dest[:2]),p[2]-dest[2],
                     min(ctrl.age,40)/40,(ctrl.budget-ctrl.step)/ctrl.budget,
                     float("microwave" in ctrl.language),float(ctrl.attempts>0)])


class Protected(ReviewServo):
    """Prevent inherited transport heuristics from independently opening the gripper."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,variant="no_recovery",**kwargs)
        self.width43 = None
        self.counts.update(veto43=0)

    def retry(self):
        if self.phase in ("lift","carry"):
            self.counts["veto43"] += 1
            return False
        return super().retry()

    def infer(self,p):
        x = super().infer(p)
        if self.phase=="carry":
            self.loss_ticks = 0
        return x

    def observe43(self,p):
        if self.phase!="carry":
            self.width43 = None
        elif self.width43 is None:
            self.width43 = abs(float(p[7]-p[8]))
        return features(self,p)

    def recover43(self,p):
        if self.specialized:
            self.restart(p)
        else:
            self.retries += 1
            self.attempts += 1
            self.enter("retry")
        self.search = (self.slot,p[:3]-self.offset,0,None)
        return np.array([0.,0.,.15,0.,0.,0.,-1.])


def refine(action,phase,age,p,pose,offset):
    a = action.copy()
    if phase=="place":
        a[:2] *= .78
        a[2] = max(-.17,a[2])
    elif phase=="release" and age<=3:
        a[:6] *= .15
    elif phase=="retract" and age<=4:
        a[:2] = 0.
        a[2] = np.clip(a[2],0,.22)
    elif phase in ("insert","push"):
        # Align perpendicular to the entrance, then advance along its depth.
        direction = pose["dest"][:2]-pose["center"][:2]
        direction = direction/max(np.linalg.norm(direction),1e-6)
        err = pose["dest"]-(p[:3]-offset)
        depth = direction@err[:2]
        lateral = err[:2]-depth*direction
        a[:2] += np.clip(3*lateral,-.12,.12)
        if phase=="insert":
            a[2] += np.clip(2*err[2],-.08,.08)
        aligned = np.linalg.norm(lateral)<.045 and abs(err[2])<.08
        if aligned:
            a[:2] += direction*np.clip(1.3*depth,0,.18)
        else:
            a[:2] -= .65*direction*max(0,direction@a[:2])
    return np.clip(a,-1.,1.)
