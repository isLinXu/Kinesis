"""Contact-frame constraints using training calibration and estimated visual anchors."""
import numpy as np


def unit(v):
    return v/max(1.e-8,np.linalg.norm(v))


def clamp_axis(action,axis,error,limit=.16):
    axis = unit(axis)
    lateral = error-axis*(axis@error)
    correction = np.clip(9*lateral,-limit,limit)
    correction -= axis*(axis@correction)
    return axis*np.clip(axis@action,0.,.8)+correction


def hinge_step(action,ee,handle,anchor,axis,ref):
    """Estimate angular progress from the end-effector after contact."""
    axis = unit(axis)
    plane = np.eye(3)-np.outer(axis,axis)
    r0 = plane@(handle-anchor)
    radius = np.linalg.norm(r0)
    if radius<.01:
        return action.copy()
    radial = unit(plane@(ee-anchor))
    if np.linalg.norm(radial)<.5:
        radial = unit(r0)
    tangent = np.cross(axis,radial)
    # Preserve the demonstration contact height while tracking the arc.
    err = anchor+radial*radius+axis*(axis@(ref-anchor))-ee
    return clamp_axis(action,tangent,err,.14)


def constrain(op,phase,pose,ee,action,ref):
    src,dst = pose["center"],pose["dest"]
    out = action.copy()
    if pose["drawer"] and phase in ("pull","push"):
        axis = pose["rot"][:,0]*(1 if op=="open" else -1)
        out[:3] = clamp_axis(action[:3],axis,ref-ee)
    elif op=="turnon" and phase=="rotate":
        out[:3] = hinge_step(action[:3],ee,src,dst,np.array([0.,0.,1.]),ref)
    elif op=="close" and phase=="swing":
        out[:3] = hinge_step(action[:3],ee,src,dst,np.array([0.,0.,1.]),ref)
    elif phase=="insert":
        out[:3] = clamp_axis(action[:3],unit(dst-src)*[1.,1.,0.],ref-ee,.18)
    else:
        return None
    return np.clip(out,-1,1)


def consensus(first,second,limit=.035):
    if first is None or second is None or np.linalg.norm(first-second)>limit:
        return None
    return .4*first+.6*second
