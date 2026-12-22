"""Version 21. Check depth stability while stationary before a fresh pose solve."""
import numpy as np
from .action_space import encode,decode
from .detail_task import audit as verify
from .shift_task import ShiftWorld,ShiftSession,ShiftController
from .visual_pick import Blocked
from .volume_task import experiment as volume_experiment
from .volume_world import view


def stable(read):
    previous = None
    for i in range(3):
        z = read()
        if previous is not None:
            valid = (z>0)&(previous>0)&np.isfinite(z)&np.isfinite(previous)
            if valid.mean()>.6 and np.quantile(abs(z[valid]-previous[valid]),.98)<=.003:
                return i+1
        previous = z.copy()
    raise Blocked("depth_unstable")


class ConsensusWorld(ShiftWorld):
    PHYSICS_VERSION = physics_version = 21
    bias = False

    def rgbd(self,*args,**kwargs):
        rgb,z,k = super().rgbd(*args,**kwargs)
        if self.bias:
            z = z+.012
            self.bias = False
        return rgb,z,k


class ConsensusController(ShiftController):
    def refresh(self):
        s = self.session
        s.env.bias = not self.injected and s.requested in ("turn","combo")
        scans = stable(lambda:view(s.env,0.,s.occlusion)[1])
        s.log.append(dict(task="depth_check",tick=s.ep.tick,scans=scans))
        super().refresh()

    def step(self,state):
        a = super().step(state)
        frame = self.session.env.tcp_rotation
        action,R = decode(encode(frame,a[:3],self.rotation,a[3]),frame,"panda")
        self.rotation = R.tolist()
        return action


class ConsensusSession(ShiftSession):
    world_type = ConsensusWorld
    controller_type = ConsensusController

    def run(self):
        result = super().run()
        self.ep.events[-1]["policy"] = "consensus"
        return result


def experiment(seed,payload):
    if "volumes" in payload:
        raise ValueError("use poses with consensus mode")
    return volume_experiment(seed,dict(payload,volumes=payload.get("poses")),ConsensusSession)


def audit(data):
    return verify(data,ConsensusSession,"consensus")
