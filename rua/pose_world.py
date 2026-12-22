"""Calibrated multi-view reconstruction and tilted support scenes."""
import numpy as np
from scipy.spatial.transform import Rotation
from .volume_world import VolumeWorld,view
from .multitask import COLORS
from .vla_geometry import COLORS as RGB,cloud,grasp,reachable
from .reconstruction import plane
from .visual_pick import Blocked


class TiltedWorld(VolumeWorld):
    PHYSICS_VERSION = physics_version = 17

    def __init__(self,seed,poses=None):
        self.poses = {} if poses is None else poses
        if not isinstance(self.poses,dict) or set(self.poses)-set(COLORS[:3]):
            raise ValueError("invalid pose colors")
        for angles in self.poses.values():
            if (not isinstance(angles,list) or len(angles)!=3 or
                any(type(x) not in (float,int) for x in angles) or
                not np.isfinite(angles).all() or max(map(abs,angles[:2]))>12 or abs(angles[2])>180):
                raise ValueError("expected roll and pitch within 12 degrees and yaw within 180")
        super().__init__(seed)

    def populate(self):
        super().populate()
        rng = np.random.default_rng(1250000+self.seed)
        for i,obj in enumerate(self.objects.values()):
            color = COLORS[(self.seed+i)%3]
            default = [*list(rng.uniform(3,8,2)*rng.choice([-1,1],2)),rng.uniform(-48,48)]
            rot = Rotation.from_euler("xyz",self.poses.get(color,default),degrees=True)
            base = [*obj.pos[:2],.034]
            obj.support = dict(pos=base,quat=np.roll(rot.as_quat(),1).tolist())
            obj.pos = (base+rot.apply([0,0,.045])).tolist()
            width = rng.uniform(.038,.046)
            length = rng.uniform(.089,.098)
            # A full top grasp face and stepped lower shoulders.
            obj.volumes = [[0.,0.,.008,width,length,.044]]
            for side in (-1,1):
                obj.volumes.append([0.,side*length*.32,-.022,width+.012,length*.36,.016])

    def get_observation(self):
        obs = super().get_observation()
        boxes = obs["robot"].get("boxes")
        if boxes:
            for k,obj in self.objects.items():
                boxes["pad_"+k] = dict(**obj.support,color="#575c66",size=[.094,.122,.03])
        return obs


def surface_pose(xyz):
    surface = plane(xyz)
    pose = grasp(surface)
    rot = np.array(pose["rotation"])
    center = np.array(pose["tcp"])+rot[:,2]*.019
    pose["center"] = center.tolist()
    pose["normal"] = (-rot[:,2]).tolist()
    return pose,surface


def reconstruct(env,mode,extra=False):
    samples = {k:[] for k in COLORS[:3]}
    for offset in ((0.,-.265,.265,-.145,.145) if extra else (0.,-.265,.265)):
        bgr,z,k = view(env,offset,mode)
        rgb = bgr[:,:,::-1].astype(float)
        for c,parts in samples.items():
            mask = np.sum((rgb-RGB[c])**2,axis=2)<32**2
            parts.append(cloud(z,k,mask,offset))
    rows,features,colored = {},{},[]
    for color,parts in samples.items():
        if sum(len(p)>=35 for p in parts)<2:
            raise Blocked("insufficient_views")
        xyz = np.concatenate(parts)
        _,ix = np.unique(np.rint(xyz/.002),axis=0,return_index=True)
        pose,surface = surface_pose(xyz[ix])
        rows[color] = dict(color=color,xy=pose["center"][:2],pose=pose,views=len(parts),
                           pixels=list(map(len,parts)),voxels=len(ix))
        features[color] = surface
        colored.append(np.c_[np.tile(np.array(RGB[color])/255,(len(surface),1)),
                             surface[:,:2],1-surface[:,2]])
    return rows,features,np.concatenate(colored).astype("f")
