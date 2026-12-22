"""Seeded, simulation-only trials. No semantic names or catalogue aliases."""
import numpy as np

from .embodiment import SceneObject
from .panda_sim import PandaSim


class VisualPanda(PandaSim):
    PHYSICS_VERSION = physics_version = 4

    def __init__(self, seed):
        if type(seed) is not int or not 0 <= seed < 1000000:
            raise ValueError("Invalid scene seed")
        self.seed = seed
        super().__init__()

    def get_observation(self):
        obs = super().get_observation()
        if hasattr(self,"data") and "body_0" in self.objects:
            obs["robot"]["boxes"] = {k:dict(size=[2*o.radius,2*o.radius,o.height],
                color=o.hex_color, quat=self.data.body(k).xquat.round(6).tolist())
                for k,o in self.objects.items()}
        return obs

    def populate(self):
        rng = np.random.default_rng(self.seed)
        self.objects = {}
        colors = rng.permutation(["#be69ea", "#35daa4", "#ffd557", "#4789ef", "#e44555"])
        for i, side in enumerate((-1, 1)):
            oid = f"body_{i}"
            height = float(rng.uniform(.054, .090))
            self.objects[oid] = SceneObject(
                oid, "", "", [], "", str(colors[i]), "cube",
                [float(side*rng.uniform(.12,.245)), float(rng.uniform(.065,.16)), height/2],
                radius=float(rng.uniform(.020,.031)), height=height, mass=float(rng.uniform(.10,.34)))


class ClutterPanda(VisualPanda):
    PHYSICS_VERSION = physics_version = 5

    def populate(self):
        rng = np.random.default_rng(self.seed)
        colors = rng.permutation(["#be69ea", "#35daa4", "#ffd557", "#4789ef", "#e44555"])
        self.objects = {}
        for i,x in enumerate((-.234,-.124,.124,.234)):
            oid = f"body_{i}"
            h = float(rng.uniform(.055,.089))
            self.objects[oid] = SceneObject(
                oid, "", "", [], "", str(colors[i]), "cube",
                [float(x+rng.uniform(-.01,.01)),float(rng.uniform(.075,.155)),h/2],
                radius=float(rng.uniform(.021,.029)),height=h,mass=float(rng.uniform(.1,.34)))


class DensePanda(VisualPanda):
    """Two staggered groups, randomized payload mass and finger friction."""
    PHYSICS_VERSION = physics_version = 6

    def populate(self):
        rng = np.random.default_rng(self.seed)
        colors = rng.permutation(["#be69ea","#35daa4","#ffd557","#4789ef","#e44555","#f28d44"])
        self.objects = {}
        for i,x in enumerate((-.239,-.18,-.121,.121,.18,.239)):
            oid = f"body_{i}"
            h = float(rng.uniform(.055,.088))
            y = rng.uniform(.045,.059) if i in (1,4) else rng.uniform(.141,.166)
            self.objects[oid] = SceneObject(
                oid,"","",[],"",str(colors[i]),"cube",
                [float(x+rng.uniform(-.006,.006)),float(y),h/2],
                radius=float(rng.uniform(.021,.028)),height=h,mass=float(rng.uniform(.15,.54)))

    def reset(self):
        obs = super().reset()
        rng = np.random.default_rng(self.seed+1000000)
        for fid in self.fingers:
            self.model.geom_friction[fid,0] = .3
        for oid in self.objects:
            self.model.geom(oid).friction[0] = rng.uniform(.34,.85)
        return obs


class StackPanda(VisualPanda):
    """Two two-tier stacks and two unstacked distractors."""
    PHYSICS_VERSION = physics_version = 7

    def populate(self):
        rng = np.random.default_rng(self.seed)
        self.objects = {}
        colors = rng.permutation(["#be69ea","#35daa4","#ffd557","#4789ef","#e44555","#f28d44"])
        for i in range(6):
            oid = f"body_{i}"
            x = (-1 if i<3 else 1)*float(rng.uniform(.165,.21))
            y = float(rng.uniform(.09,.145))
            level = i%3
            if level==1:
                x,y = self.objects[f"body_{i-1}"].pos[:2]
            elif level==2:
                x,y = (.30 if i>2 else -.30),.055
            self.objects[oid] = SceneObject(oid,"","",[],"",str(colors[i]),"cube",
                [x,y,.09 if level==1 else .03],radius=.025 if level else .028,
                height=.06,mass=float(rng.uniform(.16,.36)))

class GraphPanda(VisualPanda):
    """Two towers, one to three layers within the depth sensor envelope."""
    PHYSICS_VERSION = physics_version = 8

    def populate(self):
        rng = np.random.default_rng(self.seed)
        self.objects = {}
        self.depth = 1+self.seed%3
        colors = rng.permutation(["#be69ea","#35daa4","#ffd557","#4789ef","#e44555","#f28d44"])
        for sign in (-1,1):
            x = sign*float(rng.uniform(.165,.20))
            y = float(rng.uniform(.095,.135))
            for level in range(self.depth):
                i = len(self.objects)
                oid = f"body_{i}"
                self.objects[oid] = SceneObject(oid,"","",[],"",str(colors[i]),"cube",
                    [x,y,.03+.06*level],radius=.028-.002*level,
                    height=.06,mass=float(rng.uniform(.16,.32)))


class SpatialPanda(VisualPanda):
    """Two offset stacks with independently sampled mass, color and overhang."""
    PHYSICS_VERSION = physics_version = 9

    def populate(self):
        rng = np.random.default_rng(self.seed)
        colors = rng.permutation(["#be69ea","#35daa4","#ffd557","#4789ef","#e44555","#f28d44"])
        self.objects = {}
        for sign in (-1,1):
            x,y = sign*rng.uniform(.17,.195),rng.uniform(.095,.125)
            angle = rng.uniform(0,2*np.pi)
            radius = rng.uniform(.015,.019)
            for level in (0,1):
                i = len(self.objects)
                oid = f"body_{i}"
                pos = [float(x+level*radius*np.cos(angle)),float(y+level*radius*np.sin(angle)),.03+.06*level]
                self.objects[oid] = SceneObject(oid,"","",[],"",str(colors[i]),"cube",
                    pos,radius=.025 if level else .029,height=.06,mass=float(rng.uniform(.16,.31)))


class SemanticPanda(VisualPanda):
    PHYSICS_VERSION = physics_version = 10

    def populate(self):
        rng = np.random.default_rng(self.seed)
        self.objects = {}
        x,y = float(rng.uniform(-.19,-.16)),float(rng.uniform(.097,.125))
        gap = float(rng.uniform(.041,.046))
        colors = ["#4789ef","#e44555"]
        if self.seed%2:
            colors.reverse()
        for i,(shape,pos,color,r) in enumerate([
            ("cube",[x,y-gap,.03],"#ffd557",.022),
            ("cube",[x,y+gap,.03],"#35daa4",.022),
            ("beam",[x,y,.09],colors[0],.025),
            ("cylinder",[float(rng.uniform(.16,.19)),float(rng.uniform(.10,.13)),.03],colors[1],.026)]):
            key = f"body_{i}"
            self.objects[key] = SceneObject(key,"","",[],"",color,shape,pos,
                                            radius=r,height=.06,mass=float(rng.uniform(.16,.24)))

    def get_observation(self):
        obs = super().get_observation()
        boxes = obs["robot"].get("boxes")
        if boxes:
            boxes["body_2"]["size"][1] = .13
            boxes["body_3"]["shape"] = "cylinder"
        return obs


class VLAPanda(VisualPanda):
    """Randomized colored bars. Motion is commanded in the measured tool frame."""
    PHYSICS_VERSION = physics_version = 11

    def populate(self):
        rng = np.random.default_rng(self.seed)
        self.objects = {}
        palette = ["#e44555","#4789ef","#35daa4","#ffd557"]
        for i,sign in enumerate((-1,1)):
            key = f"body_{i}"
            p = [float(sign*rng.uniform(.18,.205)),float(rng.uniform(.095,.135)),.03]
            obj = SceneObject(key,"","",[],"",palette[(self.seed+i)%4],"bar",p,
                              radius=float(rng.uniform(.022,.027)),height=.06,mass=float(rng.uniform(.15,.28)))
            obj.yaw = float(sign*rng.uniform(.25,.75))
            self.objects[key] = obj

    def reset(self):
        obs = super().reset()
        self.model.geom("obstacle").rgba[:3] = [1,0,1]
        return obs

    def get_observation(self):
        obs = super().get_observation()
        for box in obs["robot"].get("boxes",{}).values():
            box["size"][1] = .094
        return obs


class FoundationPanda(VLAPanda):
    """Independent roll, pitch and yaw on two inclined rigid supports."""
    PHYSICS_VERSION = physics_version = 12

    def populate(self):
        from scipy.spatial.transform import Rotation
        super().populate()
        rng = np.random.default_rng(self.seed+2000000)
        for o in self.objects.values():
            roll,pitch = rng.uniform(.055,.145,2)*rng.choice([-1,1],2)
            rot = Rotation.from_euler("xyz",[roll,pitch,o.yaw])
            base = [*o.pos[:2],.032]
            o.pos = (np.array(base)+rot.apply([0,0,.045])).tolist()
            o.support = dict(pos=base,quat=np.roll(rot.as_quat(),1).tolist())

    def get_observation(self):
        obs = super().get_observation()
        boxes = obs["robot"].get("boxes")
        if boxes:
            for key,obj in self.objects.items():
                boxes["pad_"+key] = dict(**obj.support,color="#575c66",size=[.094,.122,.03])
        return obs


class MultiPanda(FoundationPanda):
    """Four physical objects. Convex outlines are compiled as collision meshes."""
    PHYSICS_VERSION = physics_version = 13

    def populate(self):
        from scipy.spatial.transform import Rotation
        from scipy.spatial import ConvexHull
        super().populate()
        rng = np.random.default_rng(3000000+self.seed)
        palette = ["#e44555","#4789ef","#35daa4","#ffd557"]
        for i in range(4):
            key = f"body_{i}"
            if i>=2:
                o = SceneObject(key,"","",[],"",palette[(self.seed+i)%4],"bar",
                    [(-1 if i==2 else 1)*.066,.19,.03],radius=.023,height=.06,mass=.16)
                o.yaw = rng.uniform(-.6,.6)
                self.objects[key] = o
            o = self.objects[key]
            family = (self.seed//4+i)%4
            r,h = o.radius,float(rng.uniform(.038,.048))
            if family==0:
                points = [[-r,-h*.65],[0,-h],[r,-h*.65],[r,h*.65],[0,h],[-r,h*.65]]
            elif family==1:
                points = [[x*r,y*h] for x,y in [(-1,-.6),(-.55,-1),(.55,-1),(1,-.6),(1,.6),(.55,1),(-.55,1),(-1,.6)]]
            elif family==2:
                a = np.arange(24)*np.pi/12
                points = np.c_[r*np.cos(a),r*np.sin(a)]
            else:
                # Novel asymmetric hull with a central pair of parallel faces.
                p = np.vstack([rng.uniform([-.95,-1],[.95,1],(18,2)),[[-1,-.52],[-1,.52],[1,-.52],[1,.52]]])
                points = p[ConvexHull(p).vertices]*[r,h]
            o.outline = np.asarray(points).tolist()
            o.family = ("hexagon","bevel","round","hull")[family]
            if i<2:
                tilt = rng.uniform(.07,.18,2)*rng.choice([-1,1],2)
                rot = Rotation.from_euler("xyz",[*tilt,rng.uniform(-1.1,1.1)])
                o.support["quat"] = np.roll(rot.as_quat(),1).tolist()
                o.pos = (o.support["pos"]+rot.apply([0,0,.045])).tolist()

    def get_observation(self):
        obs = VLAPanda.get_observation(self)
        boxes = obs["robot"].get("boxes")
        if boxes:
            for k,o in self.objects.items():
                boxes[k].update(outline=o.outline,size=[1.,1.,o.height])
                if hasattr(o,"support"):
                    boxes["pad_"+k] = dict(**o.support,color="#575c66",size=[.094,.122,.03])
        return obs


class CompoundPanda(VisualPanda):
    """Each footprint is a union of non-overlapping boxes on one free body."""
    PHYSICS_VERSION = physics_version = 14
    PARTS = {
        "tee":[(0,-12,40,72),(0,36,84,24)],
        "spool":[(0,0,40,54),(0,38,76,22),(0,-38,76,22)],
        "step":[(0,0,40,96),(-30,-34,20,28),(30,34,20,28)],
        "fork":[(0,-16,46,64),(-20,24,22,48),(20,24,22,48)],
    }

    def populate(self):
        rng = np.random.default_rng(self.seed)
        self.objects = {}
        for i,x in enumerate([-.195,.195,0.]):
            k = f"body_{i}"
            color = ("#e44555","#4789ef","#35daa4")[(self.seed+i)%3]
            o = SceneObject(k,"","",[],"",color,"bar",[x+rng.uniform(-.012,.012),
                rng.uniform(.1,.14) if i<2 else .18,.03],radius=.022,height=.06,mass=float(rng.uniform(.14,.23)))
            o.yaw = float(rng.uniform(-.75,.75))
            o.family = list(self.PARTS)[(self.seed+i)%4]
            pieces = self.PARTS[o.family]
            if 213000<=self.seed<214000 and i==0:
                o.family = "offset_tee"
                pieces = [(0,-12,42,72),(10,36,84,24)]
            o.pieces = (np.array(pieces)*rng.uniform(.00096,.00104)).tolist()
            self.objects[k] = o

    def get_observation(self):
        obs = super().get_observation()
        for k,b in obs["robot"].get("boxes",{}).items():
            b.update(pieces=self.objects[k].pieces,size=[1.,1.,.06])
        return obs
