"""Training and audit only. Contact-point tangential velocity from body Jacobians."""
import numpy as np


def side(name):
    if not name.startswith("gripper"):
        return None
    if "leftfinger" in name or "finger_joint1" in name:
        return 0
    if "rightfinger" in name or "finger_joint2" in name:
        return 1
    return None


def tips(sim,bodies,src):
    import mujoco
    model,data = sim.model._model,sim.data._data
    force = np.zeros(6)
    loads = np.zeros(2)
    speeds = np.zeros(2)
    jac = np.empty((3,model.nv))
    for i in range(data.ncon):
        c = data.contact[i]
        a,b = int(c.geom1),int(c.geom2)
        if side(bodies[b]) is not None:
            a,b = b,a
        k = side(bodies[a])
        if k is None or not bodies[b].startswith(src):
            continue
        mujoco.mj_contactForce(model,data,i,force)
        if force[0]<=0:
            continue
        loads[k] += force[0]
        vel = np.zeros(3)
        for geom,sign in ((a,1),(b,-1)):
            mujoco.mj_jac(model,data,jac,None,c.pos,int(model.geom_bodyid[geom]))
            vel += sign*(jac@data.qvel)
        speeds[k] = max(speeds[k],np.linalg.norm(c.frame.reshape(3,3)[1:]@vel))
    return [*loads.tolist(),*speeds.tolist()]


class DropAudit:
    """Require target-specific bilateral grasp, sustained loss and relative separation."""
    def __init__(self):
        self.held = self.lost = 0
        self.offset = None
        self.drop = self.reacquired = None

    def step(self,t,phase,contact,offset,elevated=True):
        both = elevated and min(contact[:2])>.1
        self.held = self.held+1 if both else 0
        if self.held>=2 and phase in ("lift","carry"):
            self.offset = offset.copy()
            if self.drop is not None and self.reacquired is None:
                self.reacquired = t
        self.lost = self.lost+1 if max(contact[:2])<.05 else 0
        if (self.drop is None and self.offset is not None and self.lost>=2
                and phase in ("carry","lift","retry") and np.linalg.norm(offset-self.offset)>.025):
            self.drop = t
