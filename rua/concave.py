"""Local finger contact and free-space tests over a fused top surface."""
import numpy as np
from .visual_pick import Blocked
from .vla_geometry import COLORS, cloud, reachable


def contacts(points):
    p = np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<90 or not np.isfinite(p).all():
        raise Blocked("insufficient_surface")
    center = p.mean(0)
    best = None
    for a in np.linspace(-1.1,1.1,45):
        c,s = np.cos(a),np.sin(a)
        rot = np.array([[-s,c,0],[c,s,0],[0,0,-1.]])
        u,v,_ = ((p-center)@rot).T
        for offset in np.arange(-.025,.026,.005):
            # Jaw width must hold over the entire pad length. Avoid bridging a notch.
            band = abs(u-offset)<.013
            if band.sum()<32:
                continue
            section = v[band]
            lo,hi = section.min(),section.max()
            span = hi-lo
            if not .032<span<.055:
                continue
            mid = (lo+hi)/2
            if np.diff(np.sort(section)).max()>.006:
                continue
            edges = [u[band & (abs(v-side)<.0028)]-offset for side in (lo,hi)]
            if any(len(e)<4 or e.min()>-.007 or e.max()<.007 for e in edges):
                continue
            if np.any((abs(u-offset)<.016)&(abs(v-mid)>span/2+.003)&(abs(v-mid)<.052)):
                continue
            cost = np.hypot(mid,offset)+.7*span+.003*abs(a)
            if best is None or cost<best[0]:
                tcp = center+rot@[offset,mid,.011]
                best = cost,dict(tcp=tcp.round(5).tolist(),rotation=rot.round(8).tolist(),
                    aperture=round(float(span),5),points=len(p))
    if not best:
        raise Blocked("no_local_contact")
    return best[1]


def survey(env,target=None):
    frames = [(x,env.rgbd(offset=x)) for x in (0.,-.28,.28)]
    rows = {}
    for color,rgb in COLORS.items():
        parts = []
        for x,(bgr,z,k) in frames:
            mask = np.all(bgr[:,:,::-1]==rgb,axis=2)&(abs(z-.94)<.002)
            parts.append(cloud(z,k,mask,x))
        if sum(len(p)>40 for p in parts)<2:
            continue
        p = np.concatenate(parts)
        _,idx = np.unique(np.rint(p/.0025),axis=0,return_index=True)
        surface = p[idx]
        rows[color] = dict(xy=surface[:,:2].mean(0).round(5).tolist(),color=color,views=3)
        if target==color:
            pose = contacts(surface)
            reachable(pose)
            rows[color]["pose"] = pose
    if len(rows)!=3:
        raise Blocked("incomplete_scene")
    return rows
