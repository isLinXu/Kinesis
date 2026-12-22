"""Antipodal surface search without shape IDs, yaw labels or body poses."""
import numpy as np
from .reconstruction import plane
from .vla_geometry import COLORS, cloud
from .visual_pick import Blocked


def antipodal(surface):
    p = np.asarray(surface)
    origin = p.mean(0)
    _,s,axes = np.linalg.svd(p-origin,full_matrices=False)
    if s[1]<.005 or s[2]>.08*s[1]:
        raise Blocked("poor_plane")
    down = axes[2] if axes[2,2]<0 else -axes[2]
    if down[2]>-.85:
        raise Blocked("tilt_limit")
    x = np.array([1.,0.,0.])-down[0]*down
    x /= np.linalg.norm(x)
    y = np.cross(down,x)
    best = None
    for angle in np.linspace(-1.35,1.35,91):
        jaw = np.cos(angle)*x+np.sin(angle)*y
        rot = np.column_stack([np.cross(jaw,down),jaw,down])
        local = (p-origin)@rot
        lo,hi = local.min(0),local.max(0)
        length,width,_ = hi-lo
        if not (.034<width<.065 and .034<length<.112):
            continue
        mid = (lo+hi)/2
        edge = [local[np.abs(local[:,1]-side)<.0025,0]-mid[0] for side in (lo[1],hi[1])]
        if any(len(a)<3 or np.min(abs(a))>.006 for a in edge):
            continue
        support = min(np.ptp(a) for a in edge)
        cost = width-.25*min(.035,support)+.003*abs(angle)
        if best is None or cost<best[0]:
            tcp = origin+rot@mid+.011*down
            best = cost,dict(tcp=tcp.round(5).tolist(),rotation=rot.round(8).tolist(),
                             aperture=round(float(width),5),points=len(p))
    if not best:
        raise Blocked("no_antipodal_pair")
    return best[1]


def scan(env,only=None,*,localize=False):
    offsets = (0.,-.32,.32) if localize else (0.,-.22,.22)
    frames = [(x,env.rgbd(offset=x)) for x in offsets]
    rows = []
    for name,color in COLORS.items():
        if only and only!=name:
            continue
        parts = []
        for x,(bgr,z,k) in frames:
            pts = cloud(z,k,np.all(bgr[:,:,::-1]==color,axis=2),x)
            if len(pts)>=30:
                parts.append(pts)
        if len(parts)<(1 if localize else 2):
            continue
        p = np.concatenate(parts)
        _,idx = np.unique(np.rint(p/.002),axis=0,return_index=True)
        try:
            surface = plane(p[idx])
            if localize:
                # Releasing a part only requires visual location, not another valid grasp.
                xy = np.median(surface[:,:2],axis=0).round(5).tolist()
                rows.append(dict(color=name,xy=xy,views=len(parts)))
                continue
            pose = antipodal(surface)
        except Blocked:
            continue
        rows.append(dict(color=name,pose=pose,xy=pose["tcp"][:2],views=len(parts)))
    return sorted(rows,key=lambda r:r["xy"][0])
