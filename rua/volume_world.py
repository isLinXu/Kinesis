"""Centimetre voxels, variable cross-sections, optical occlusion and calibrated fusion."""
import numpy as np
from .multitask import COLORS
from .visual_scene import CompoundPanda, VisualPanda
from .visual_pick import Blocked
from .vla_geometry import COLORS as RGB


def boxes(layers):
    if not isinstance(layers,list) or not 3<=len(layers)<=10:
        raise ValueError("expected 3 to 10 layers, bottom first")
    cells = set()
    size = None
    for z,layer in enumerate(layers):
        if not isinstance(layer,list) or not 3<=len(layer)<=10:
            raise ValueError("invalid layer")
        for y,row in enumerate(layer):
            if not isinstance(row,str) or not 3<=len(row)<=10 or set(row)-set("01"):
                raise ValueError("invalid voxels")
            size = size or (len(layer),len(row))
            if size!=(len(layer),len(row)):
                raise ValueError("inconsistent dimensions")
            cells.update((x,y,z) for x,c in enumerate(row) if c=="1")
    if sum(z==0 for x,y,z in cells)<8:
        raise ValueError("insufficient base")
    pending = {min(cells)}
    seen = set()
    while pending:
        x,y,z = pending.pop()
        seen.add((x,y,z))
        for sign in (-1,1):
            pending |= ({(x+sign,y,z),(x,y+sign,z),(x,y,z+sign)} & cells)-seen
    if cells!=seen:
        raise ValueError("disconnected voxels")
    cx,cy,_ = np.mean(sorted(cells),axis=0)
    rects = []
    while cells:
        x,y,z = min(cells,key=lambda p:p[::-1])
        w = h = d = 1
        while (x+w,y,z) in cells:
            w += 1
        while all((u,y+h,z) in cells for u in range(x,x+w)):
            h += 1
        area = [(u,v) for u in range(x,x+w) for v in range(y,y+h)]
        while all((u,v,z+d) in cells for u,v in area):
            d += 1
        cells.difference_update((u,v,k) for u,v in area for k in range(z,z+d))
        rects.append([float((x+(w-1)/2-cx)*.01),float((cy-y-(h-1)/2)*.01),
                      (z+d/2-3)*.01,w*.01,h*.01,d*.01])
    if len(rects)>48:
        raise ValueError("excessive shape complexity")
    return rects


def geometry(family):
    bar = "00111100"
    wide = "11111111"
    hole = "11000011"
    flat = [bar]*10
    if family==0:
        return [flat]*2+[[wide]*2+[bar]*6+[wide]*2]*3+[flat]*2
    if family==1:
        return [[wide,wide]+[bar]*6+[wide,wide]]*3+[flat]*3+[[bar]*2+["00000000"]*6+[bar]*2]*2
    return [flat]*4+[[wide,hole]+[bar]*6+[hole,wide]]*2+[[wide]*2+["00000000"]*6+[wide]*2]


class VolumeWorld(CompoundPanda):
    PHYSICS_VERSION = physics_version = 16

    def __init__(self,seed,masks=None):
        self.masks = {} if masks is None else masks
        if not isinstance(self.masks,dict) or set(self.masks)-set(COLORS[:3]):
            raise ValueError("invalid volume colors")
        super().__init__(seed)

    def populate(self):
        super().populate()
        rng = np.random.default_rng(850000+self.seed)
        for i,obj in enumerate(self.objects.values()):
            color = COLORS[(i+self.seed)%3]
            parts = boxes(self.masks.get(color,geometry((self.seed+i)%3)))
            scale = rng.uniform(.95,1.05)
            obj.volumes = [[x*scale,y*scale,z,w*scale,h*scale,d] for x,y,z,w,h,d in parts]
            obj.yaw = float(rng.uniform(-.72,.72))
            obj.pos[1] += float(rng.uniform(-.025,.025))
            rgb = np.clip(np.array(RGB[color])+rng.integers(-12,13,size=3),0,255)
            obj.hex_color = "#%02x%02x%02x"%tuple(rgb)

    def get_observation(self):
        obs = VisualPanda.get_observation(self)
        for k,b in obs["robot"].get("boxes",{}).items():
            b.update(pieces=self.objects[k].volumes,size=[1.,1.,1.])
        return obs


def view(env,offset,occlusion):
    bgr,z,k = env.rgbd(offset=offset)
    # Three opaque strips between lens and table. Apply to both channels.
    u = np.arange(z.shape[1])
    screen_x = offset+(u-k[0][2])*.45/k[0][0]
    blocked = np.zeros(len(u),bool)
    if occlusion=="bars":
        blocked = np.min(abs(screen_x[:,None]-np.array([-.093,0,.093])),axis=1)<.021
    elif occlusion=="opaque":
        blocked[:] = True
    elif occlusion!="clear":
        raise ValueError("invalid occlusion")
    bgr[:,blocked] = 78
    z[:,blocked] = .45
    return bgr,z,k


def observe(env,occlusion):
    points = {c:[] for c in COLORS[:3]}
    counts = []
    for offset in (0.,-.265,.265):
        bgr,z,k = view(env,offset,occlusion)
        v,u = np.where((z>.88)&(z<.985))
        rgb = bgr[v,u,::-1].astype(float)
        d = z[v,u]
        cloud = np.c_[rgb/255,offset+(u-k[0][2])*d/k[0][0],(k[1][2]-v)*d/k[1][1],d]
        count = {}
        for c in points:
            p = cloud[np.linalg.norm(rgb-RGB[c],axis=1)<32]
            points[c].append(p)
            count[c] = len(p)
        counts.append(count)
        if occlusion=="clear" and min(count.values())>=200:
            break
    rows, combined = {},[]
    for c,parts in points.items():
        pts = np.concatenate(parts)
        # Select the uppermost sample in each projected cell. Side walls otherwise bias PCA.
        pts = pts[np.argsort(pts[:,5],kind="stable")]
        _,ix = np.unique(np.round(pts[:,3:5]/.003),axis=0,return_index=True)
        pts = pts[ix]
        if len(pts)<180:
            raise Blocked("insufficient_views")
        xy = pts[:,3:5]
        center = xy.mean(0)
        cov = np.cov(xy.T)
        theta = .5*np.arctan2(-2*cov[0,1],cov[1,1]-cov[0,0])
        jaw = (xy-center)@np.array([np.cos(theta),np.sin(theta)])
        along = (xy-center)@np.array([-np.sin(theta),np.cos(theta)])
        section = jaw[abs(along)<.013]
        width = float(np.ptp(section)) if len(section) else 0.
        rows[c] = dict(color=c,xy=center.tolist(),theta=float(theta),views=len(counts),
                       pixels=[r[c] for r in counts],pose=dict(aperture=width),
                       support=len(section),gap=float(np.diff(np.sort(section)).max()) if len(section)>1 else 1.)
        combined.append(pts)
    return rows,np.concatenate(combined).astype("f")


def overhead(cloud):
    """Orthographic rendering of observed samples. Never fill gaps from body poses."""
    image = np.full((192,304,3),128,dtype=np.uint8)
    pts = cloud[np.argsort(-cloud[:,5],kind="stable")]
    u = np.rint(152+pts[:,3]*272).astype(int)
    v = np.rint(96-pts[:,4]*272).astype(int)
    keep = (u>=0)&(u<304)&(v>=0)&(v<192)
    image[v[keep],u[keep]] = np.rint(pts[keep,2::-1]*255).astype(np.uint8)
    return image
