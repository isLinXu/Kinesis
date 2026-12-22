"""Short-horizon configuration-space checks using estimated LIBERO microwave pose."""
import numpy as np

# Cavity frame centred on heating region, X right, Y inward, Z up.
WALLS = np.array([
    [-.158,.0015,-.0025,.0145,.09955,.0935],
    [.118,.0015,-.0025,.0545,.09955,.0935],
    [-.0405,.0855,-.0025,.1035,.015,.0935],
    [-.04,-.0135,.0815,.1035,.0845,.0095],
    [-.04,-.014,-.084,.1035,.084,.012],
    [.13,-.1085,-.0025,.0425,.012,.0925]])
HINGE = np.array([-.1725,-.098,0.])


def door(angle):
    c,s = np.cos(angle),np.sin(angle)
    return np.array([[c,s,0],[-s,c,0],[0,0,1]])


def sweep(start,ends,center,half):
    """Vectorized segment vs Minkowski-expanded axis-aligned boxes."""
    delta = ends[:,None,:]-start
    fixed = np.abs(delta)<1e-10
    q = center-start
    a = (q-half)/np.where(fixed,1.,delta)
    b = (q+half)/np.where(fixed,1.,delta)
    enter = np.max(np.where(fixed,-np.inf,np.minimum(a,b)),axis=2)
    leave = np.min(np.where(fixed,np.inf,np.maximum(a,b)),axis=2)
    parallel = np.any(fixed & (np.abs(q)>half),axis=2)
    return np.any((np.maximum(enter,0)<=np.minimum(leave,1)) & ~parallel,axis=1)


def plan(point,target,handle,rotation,nominal,load):
    # Fixed yaw in this task. Inflate the mug envelope by handle projection.
    src = point-target
    extent = np.array([.039,.039,.048])+.016*np.abs(rotation[:,1])
    phi = handle-target-HINGE
    angle = np.clip(np.arctan2(phi[1],phi[0])+.08,-2.094,0.)
    corridor = np.array([-.04,-.006,0.])
    waypoint = corridor.copy()
    if src[1]<-.09 and (abs(src[0]+.04)>.031 or abs(src[2])>.022):
        waypoint[1] = -.16
    desired = np.clip(10*(waypoint-src),-.42,.42)
    options = np.vstack((nominal[:3],desired,.5*(nominal[:3]+desired),
                         desired+np.vstack((np.eye(3),-np.eye(3)))*.22,np.zeros(3)))
    options = np.clip(options,-.6,.6)
    if load>25:
        options *= .45
    ends = src+.035*options
    blocked = sweep(src,ends,WALLS[:,:3],WALLS[:,3:]+extent)
    # Open door and the first part of the closing arc.
    for theta in np.linspace(angle,min(angle+.18,0.),4):
        r = door(theta)
        blocked |= sweep(r@(src-HINGE),(ends-HINGE)@r.T,
                         np.array([[.1295,-.013,0.]]),np.array([[.1295,.012,.0925]])+abs(r)@extent)
    cost = np.linalg.norm(ends-waypoint,axis=1)+.012*np.linalg.norm(options-nominal[:3],axis=1)
    a = nominal.copy()
    if blocked.all():
        # If the estimate is already inside an inflated wall, recenter
        # without pushing deeper until a collision-free sweep is found.
        a[:3] = np.clip(desired,-.16,.16)
        a[1] = min(a[1],0.)
    else:
        a[:3] = options[np.argmin(np.where(blocked,np.inf,cost))]
    return a,[float(angle),int(blocked.sum()),bool(blocked.all()),src.tolist()]
