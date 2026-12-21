"""Action history and filtered image tracks. No simulator or goal-state interface."""
import numpy as np
from scipy.spatial.transform import Rotation

PHASES = ("approach","descend","close","lift","carry","place","release","retract","retry","pull")


def rotvec(R):
    return Rotation.from_matrix(R).as_rotvec()


def features(ctrl,p):
    j = ctrl.slot
    tr = ctrl.tracks[j]
    start = ctrl.initial[j]
    src,dst = start["center"],start["dest"]
    offset = getattr(ctrl,"offset",np.zeros(3))
    prev = ctrl.hist[-1] if ctrl.hist else p
    old = ctrl.hist[-5] if len(ctrl.hist)>=5 else prev
    phase = [float(ctrl.phase==s) for s in PHASES]
    # Include approach geometry, jaw closure/deflection and support-relative motion.
    jaw = lambda x: abs(float(x[7]-x[8]))
    return np.r_[phase, min(ctrl.age,40)/40, ctrl.attempts, float(len(ctrl.initial)>1),
                 p[:3]-src,p[:3]-dst,p[:3]-tr.pos,tr.pos-dst,offset,
                 p[:3]-prev[:3],p[:3]-old[:3],jaw(p),jaw(p)-jaw(prev),jaw(p)-jaw(old),
                 p[3:7],tr.velocity,rotvec(tr.rot@start["rot"].T),
                 start["grasp"]-src,dst-src,tr.speed,
                 float(start["drawer"]),float("bowl" in ctrl.language),
                 float("basket" in ctrl.language),float("mug" in ctrl.language),
                 float("wine" in ctrl.language)]
