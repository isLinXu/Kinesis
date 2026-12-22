"""Calibrated RGB-D point sets, planar parallel-jaw frames and swept clearance."""
import math
import numpy as np

from .franka_kinematics import FrankaPandaKinematics
from .visual_pick import Blocked

COLORS = {"red":[228,69,85],"blue":[71,137,239],"green":[53,218,164],"yellow":[255,213,87]}


def cloud(z,k,mask,offset=0.):
    v,u = np.where(mask & np.isfinite(z) & (z>.1) & (z<1.2))
    d = z[v,u]
    return np.column_stack((offset+(u-k[0][2])*d/k[0][0],(k[1][2]-v)*d/k[1][1],1-d))


def grasp(points):
    """Estimate a right-handed TCP basis from the short axis and the plane normal."""
    p = np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<80 or not np.isfinite(p).all():
        raise Blocked("insufficient_cloud")
    center = p.mean(axis=0)
    _,s,axes = np.linalg.svd(p-center,full_matrices=False)
    if s[1]<1e-6 or s[0]<1.3*s[1] or s[2]>.09*s[1]:
        raise Blocked("poor_plane")
    down = axes[2] if axes[2,2]<0 else -axes[2]
    jaw = axes[1] if axes[1,0]>=0 else -axes[1]
    rotation = np.column_stack((np.cross(jaw,down),jaw,down))
    local = (p-center)@rotation
    span = np.ptp(local,axis=0)
    if not .034<span[1]<.069 or not .083<span[0]<.11 or down[2]>-.85:
        raise Blocked("invalid_grasp")
    tcp = center+rotation@((local.max(axis=0)+local.min(axis=0))/2)+.011*down
    return dict(tcp=tcp.round(5).tolist(),rotation=rotation.round(8).tolist(),
                aperture=round(float(span[1]),5),points=len(p))


def reachable(pose):
    kin = FrankaPandaKinematics()
    xyz = pose["tcp"]
    rot = pose["rotation"]
    for z in (.24,xyz[2]):
        target = [*xyz[:2],z]
        _,fk = kin.solve_ik(target,iters=60,rotation=rot)
        if np.linalg.norm(fk["tcp_pos"]-target)>.003 or np.linalg.norm(fk["tcp_rot"]-rot)>.03:
            raise Blocked("unreachable_pose")


def perceive(image,offset=0.):
    bgr,z,k = image
    rgb = bgr[:,:,::-1]
    items = []
    for name,color in COLORS.items():
        mask = np.all(rgb==color,axis=2) & (np.abs(z-.94)<.002)
        if mask.sum()<80:
            continue
        try:
            pose = grasp(cloud(z,k,mask,offset))
        except Blocked:
            continue
        v,u = np.where(mask)
        items.append(dict(color=name,pose=pose,xy=pose["tcp"][:2],
                          bbox=list(map(int,(u.min(),v.min(),np.ptp(u)+1,np.ptp(v)+1)))))
    sphere = cloud(z,k,np.all(rgb==[255,0,255],axis=2),offset)
    obstacle = None
    if len(sphere)>12:
        fit,_,rank,_ = np.linalg.lstsq(np.column_stack((2*sphere,np.ones(len(sphere)))),
                                        np.sum(sphere**2,axis=1),rcond=None)
        if rank!=4 or abs(math.sqrt(max(0.,fit[3]+fit[:3]@fit[:3]))-.075)>.003:
            raise Blocked("uncertain_obstacle")
        obstacle = fit[:3].round(5).tolist()
    return dict(objects=sorted(items,key=lambda r:r["xy"][0]),obstacle=obstacle)


def clearance(start,end,center):
    a,b,c = map(np.asarray,(start,end,center))
    d = b-a
    t = np.clip((c-a)@d/max(d@d,1e-9),0.,1.)
    return float(np.linalg.norm(a+t*d-c))
