"""Scoring and training labels only. Force on the gripper about the EEF origin."""
import numpy as np
from scipy.spatial.transform import Rotation


def transform(wrench, frame, lever, sign, basis):
    force, moment = (sign*np.asarray(frame).reshape(3,3).T @ wrench.reshape(2,3).T).T
    return np.r_[basis @ force, basis @ (moment+np.cross(lever,force))]


def local_wrench(sim,bodies,p):
    import mujoco
    basis = Rotation.from_quat(p[3:7]).as_matrix().T
    total = np.zeros(6)
    scratch = np.zeros(6)
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        a,b = bodies[c.geom1],bodies[c.geom2]
        if a.startswith("gripper") and not b.startswith(("robot","gripper")):
            sign = -1.
        elif b.startswith("gripper") and not a.startswith(("robot","gripper")):
            sign = 1.
        else:
            continue
        mujoco.mj_contactForce(sim.model._model,sim.data._data,i,scratch)
        total += transform(scratch,c.frame,c.pos-p[:3],sign,basis)
    return total
