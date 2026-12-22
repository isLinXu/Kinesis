"""Held-out supports, scrambled positions, depth quantization and extended camera loss."""
import numpy as np
from .detail_task import ChallengeWorld,DetailController,DetailSession,audit as verify
from .visual_pick import Blocked
from .volume_task import experiment as volume_experiment

FAMILIES = ("bridge","ribs","cross","offset")


class ShiftWorld(ChallengeWorld):
    PHYSICS_VERSION = physics_version = 20

    def populate(self):
        super().populate()
        rng = np.random.default_rng(self.seed+2500000)
        for i,(obj,slot) in enumerate(zip(self.objects.values(),rng.permutation(3))):
            x = [-.18,.18,0.][slot]+rng.uniform(-.017,.017)
            y = rng.uniform(.092,.147) if slot!=2 else rng.uniform(.16,.196)
            offset = np.array([x,y])-obj.support["pos"][:2]
            obj.support["pos"][:2] = [x,y]
            obj.pos[:2] = (np.asarray(obj.pos[:2])+offset).tolist()
            obj.family = FAMILIES[(self.seed+i)%4]
            top = obj.volumes[0]
            w,l = top[3:5]
            if obj.family=="bridge":
                pieces = [[s*w*.35,0.,-.022,w*.28,l*.90,.016] for s in (-1,1)]
            elif obj.family=="ribs":
                pieces = [[0.,s*l*.33,-.022,w*.98,l*.18,.016] for s in (-1,0,1)]
            elif obj.family=="cross":
                pieces = [[0.,0.,-.018,w*.98,l*.43,.008],[0.,0.,-.026,w*.68,l*.98,.008]]
            else:
                pieces = [[s*w*.08,s*l*.24,-.022,w*.86,l*.45,.016] for s in (-1,1)]
            obj.volumes = [top,*pieces]

    def rgbd(self,*args,**kwargs):
        rgb,z,k = super().rgbd(*args,**kwargs)
        # Optical shift only. Commands and contact physics are left unchanged.
        return np.maximum(rgb.astype(np.int16)-6,0).astype("u1"),np.round(z*4000)/4000,k


class ShiftController(DetailController):
    def refresh(self):
        s = self.session
        # Fault injection occurs only once. Two full camera sweeps can be lost.
        if not self.injected and s.requested in ("combo","reacquire"):
            if s.requested=="combo":
                from .multitask import COLORS
                s.env.turn(COLORS[self.color])
            s.env.blackout = 8
            self.injected = True
        try:
            super().refresh()
        except Blocked as exc:
            if str(exc) not in ("insufficient_views","incomplete_reconstruction","unreliable_plane",
                                "surface_disagreement","weak_surface"):
                raise
            s.log.append(dict(task="resurvey",reason=str(exc),tick=s.ep.tick))
            # No control step between surveys. One final bounded attempt.
            super().refresh()


class ShiftSession(DetailSession):
    world_type = ShiftWorld
    controller_type = ShiftController

    def run(self):
        result = super().run()
        self.ep.events[-1]["policy"] = "shift"
        return result


def experiment(seed,payload):
    if "volumes" in payload:
        raise ValueError("use poses with shift mode")
    return volume_experiment(seed,dict(payload,volumes=payload.get("poses")),ShiftSession)


def audit(data):
    return verify(data,ShiftSession,"shift")
