"""Tool-frame increments in metres and radians. Positive grip opens."""
import numpy as np
from scipy.spatial.transform import Rotation


def rotation(matrix):
    m = np.asarray(matrix,float)
    if (m.shape!=(3,3) or not np.isfinite(m).all() or np.linalg.det(m)<=0
            or not np.allclose(m.T@m,np.eye(3),atol=1e-4)):
        raise ValueError("invalid orientation")
    return Rotation.from_matrix(m)


def encode(current,translation,target,grip):
    frame = rotation(current)
    return np.r_[frame.inv().apply(translation),(frame.inv()*rotation(target)).as_rotvec(),grip]


def decode(body,current,profile):
    x = np.asarray(body,float)
    if x.shape!=(7,) or not np.isfinite(x).all() or abs(x[6])>1 or np.linalg.norm(x[3:6])>np.pi:
        raise ValueError("invalid action")
    frame = rotation(current)
    delta = frame.apply(x[:3])
    if profile=="fetch":
        if np.any(x[3:6]) or np.max(abs(delta))>.05000001:
            raise ValueError("unsupported Fetch motion")
        return np.r_[delta/.05,x[6]]
    if profile=="panda":
        if np.linalg.norm(delta)>.10:
            raise ValueError("excessive displacement")
        return np.r_[delta,x[6]],(frame*Rotation.from_rotvec(x[3:6])).as_matrix()
    raise ValueError("unknown action profile")
