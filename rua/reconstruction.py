"""Calibrated multi-view surface fusion and grasp hypotheses in world coordinates."""
import numpy as np
from .vla_geometry import cloud, grasp, reachable, COLORS
from .visual_pick import Blocked


def plane(points):
    p = np.asarray(points,float)
    if len(p)<100 or not np.isfinite(p).all():
        raise Blocked("incomplete_reconstruction")
    rng = np.random.default_rng(17)
    a,b,c = p[rng.integers(0,len(p),(3,96))]
    normals = np.cross(b-a,c-a)
    normals /= np.maximum(1e-12,np.linalg.norm(normals,axis=1,keepdims=True))
    distances = np.einsum("ni,ki->nk",p,normals)-(a*normals).sum(1)
    inliers = (np.abs(distances)<.0012) & (np.abs(normals[:,2])>.85)
    best = np.argmax(inliers.sum(0))
    surface = p[inliers[:,best]]
    if len(surface)<.38*len(p):
        raise Blocked("unreliable_plane")
    return surface


def reconstruct(views):
    if len(set(x for x,_ in views))<2:
        raise Blocked("missing_baseline")
    rows = []
    for name,color in COLORS.items():
        parts = []
        for offset,(bgr,z,k) in views:
            mask = np.all(bgr[:,:,::-1]==color,axis=2)
            p = cloud(z,k,mask,offset)
            if len(p)>30:
                parts.append(p)
        if len(parts)<2:
            continue
        points = np.concatenate(parts)
        _,idx = np.unique(np.rint(points/.002),axis=0,return_index=True)
        surface = plane(points[idx])
        pose = grasp(surface)
        reachable(pose)
        rows.append(dict(color=name,pose=pose,xy=pose["tcp"][:2],views=len(parts),
                         voxels=len(idx),surface=surface[::max(1,len(surface)//48)].round(5).tolist()))
    if len(rows)!=2:
        raise Blocked("missing_instance")
    return sorted(rows,key=lambda r:r["xy"][0])


def scan(env):
    return reconstruct([(x,env.rgbd(offset=x)) for x in (0.,-.22,.22)])
