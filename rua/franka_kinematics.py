"""Exact 7-DOF Franka Emika Panda Forward & Differential Inverse Kinematics.

Derived verbatim from google-deepmind/mujoco_menagerie franka_emika_panda/panda.xml
so backend physics, JEPA MPC, and the Three.js WebGL2 Franka Panda visual meshes
agree to sub-millimeter precision.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np

# Base mount on rear of workbench, rotated +90 deg about +Z so Panda +X faces table +Y
BASE_POS = np.array([0.0, -0.44, 0.0], dtype=np.float64)
BASE_YAW = math.pi * 0.5

# Joint limits verbatim from panda.xml
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)

# Comfortable elbow-up tabletop manipulation posture (nullspace bias)
Q_HOME = np.array([0.0, -0.32, 0.0, -2.22, 0.0, 1.90, 0.7854], dtype=np.float64)


def _quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rz(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_tf(pos: Tuple[float, float, float], quat: Tuple[float, float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_to_rot(*quat)
    T[:3, 3] = pos
    return T


# Exact static parent->child link transforms from panda.xml
T_WORLD_LINK0 = _make_tf((0.0, -0.44, 0.0), (math.cos(BASE_YAW * 0.5), 0.0, 0.0, math.sin(BASE_YAW * 0.5)))

LINK_STATIC_TFS = [
    _make_tf((0.0, 0.0, 0.333), (1.0, 0.0, 0.0, 0.0)),        # link0 -> link1
    _make_tf((0.0, 0.0, 0.0), (1.0, -1.0, 0.0, 0.0)),         # link1 -> link2
    _make_tf((0.0, -0.316, 0.0), (1.0, 1.0, 0.0, 0.0)),       # link2 -> link3
    _make_tf((0.0825, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)),       # link3 -> link4
    _make_tf((-0.0825, 0.384, 0.0), (1.0, -1.0, 0.0, 0.0)),   # link4 -> link5
    _make_tf((0.0, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)),          # link5 -> link6
    _make_tf((0.088, 0.0, 0.0), (1.0, 1.0, 0.0, 0.0)),        # link6 -> link7
]

T_LINK7_HAND = _make_tf((0.0, 0.0, 0.107), (0.9238795, 0.0, 0.0, -0.3826834))
TCP_IN_HAND = np.array([0.0, 0.0, 0.1034, 1.0], dtype=np.float64)
WRIST_CAM_IN_HAND = np.array([0.056, 0.0, 0.036, 1.0], dtype=np.float64)


class FrankaPandaKinematics:
    """Fast 7-DOF Franka Panda FK + Nullspace Damped Least-Squares IK solver."""

    def __init__(self) -> None:
        self.q = Q_HOME.copy()

    def reset(self) -> np.ndarray:
        self.q = Q_HOME.copy()
        return self.q.copy()

    def forward_kinematics(self, q: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute exact world transforms & joint origins for all 7 links + hand + TCP."""
        T = T_WORLD_LINK0.copy()
        joint_origins = np.zeros((7, 3), dtype=np.float64)
        joint_axes = np.zeros((7, 3), dtype=np.float64)
        link_positions: Dict[str, np.ndarray] = {"base": T[:3, 3].copy()}

        for i in range(7):
            T = T @ LINK_STATIC_TFS[i]
            joint_origins[i] = T[:3, 3]
            joint_axes[i] = T[:3, 2]  # All 7 Panda revolute joints rotate around local +Z
            R_j = np.eye(4, dtype=np.float64)
            R_j[:3, :3] = _rz(float(q[i]))
            T = T @ R_j
            link_positions[f"link{i + 1}"] = T[:3, 3].copy()

        T_hand = T @ T_LINK7_HAND
        tcp_pos = (T_hand @ TCP_IN_HAND)[:3]
        wrist_cam_pos = (T_hand @ WRIST_CAM_IN_HAND)[:3]

        return {
            "T_hand": T_hand,
            "tcp_pos": tcp_pos,
            "tcp_rot": T_hand[:3, :3],
            "wrist_cam_pos": wrist_cam_pos,
            "joint_origins": joint_origins,
            "joint_axes": joint_axes,
            "link_positions": link_positions,
        }

    def _desired_tcp_rotation(self, target_pos: np.ndarray, tilt: float) -> np.ndarray:
        """Top-down grasping frame aligned with base azimuth, plus optional wrist pour tilt."""
        # Hand +Z points downward along [0, 0, -1] (tilted sideways by `tilt` when pouring)
        # Hand +Y is finger opening axis (aligned across X so fingers open left-right nicely)
        # Rotate slightly with base azimuth so wrist stays comfortable across table
        dx = target_pos[0] - BASE_POS[0]
        dy = max(0.15, target_pos[1] - BASE_POS[1])
        az = math.atan2(dx, dy) * 0.45

        # Base downward rotation: hand +Z -> (0, 0, -1), hand +X -> (0, 1, 0), hand +Y -> (1, 0, 0)
        ca, sa = math.cos(-az), math.sin(-az)
        R_yaw = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Flip Z down: rotate 180 deg around X -> (1,0,0), (0,-1,0), (0,0,-1)
        R_down = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        # Apply pour tilt around world Y (tilts bottle spout toward +X right)
        ct, st = math.cos(tilt), math.sin(tilt)
        R_tilt = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], dtype=np.float64)
        return R_tilt @ R_yaw @ R_down

    def solve_ik(
        self,
        target_pos: List[float],
        wrist_tilt: float = 0.0,
        iters: int = 8,
        rotation=None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Solve smooth 7-DOF Franka IK via Nullspace Damped Least-Squares Jacobian."""
        p_des = np.asarray(target_pos, dtype=np.float64)
        R_des = self._desired_tcp_rotation(p_des, wrist_tilt) if rotation is None else np.asarray(rotation,float)
        if rotation is not None and (R_des.shape!=(3,3) or not np.isfinite(R_des).all()
                or not np.allclose(R_des.T@R_des,np.eye(3),atol=1e-5) or np.linalg.det(R_des)<.999):
            raise ValueError("invalid tool rotation")

        q = self.q.copy()
        damping = 0.045
        eye6 = np.eye(6, dtype=np.float64)
        eye7 = np.eye(7, dtype=np.float64)

        for _ in range(iters):
            fk = self.forward_kinematics(q)
            p_cur = fk["tcp_pos"]
            R_cur = fk["tcp_rot"]

            e_pos = p_des - p_cur
            # Orientation error vector from rotation matrix cross-product (fast & singularity-free)
            e_rot = 0.5 * (
                np.cross(R_cur[:, 0], R_des[:, 0])
                + np.cross(R_cur[:, 1], R_des[:, 1])
                + np.cross(R_cur[:, 2], R_des[:, 2])
            )

            if float(np.linalg.norm(e_pos)) < 4e-4 and float(np.linalg.norm(e_rot)) < 2e-3:
                break

            # Analytic 6x7 geometric Jacobian
            J = np.zeros((6, 7), dtype=np.float64)
            axes = fk["joint_axes"]
            origins = fk["joint_origins"]
            for i in range(7):
                J[:3, i] = np.cross(axes[i], p_cur - origins[i])
                J[3:, i] = axes[i]

            err = np.concatenate([e_pos * 1.0, e_rot * 0.35])
            JJt = J @ J.T + (damping ** 2) * eye6
            J_pinv = J.T @ np.linalg.solve(JJt, eye6)

            # Nullspace secondary objective: stay near natural elbow-up Franka home posture
            dq_null = 0.14 * (Q_HOME - q)
            dq = J_pinv @ err + (eye7 - J_pinv @ J) @ dq_null

            # Clamp per-iteration step for smoothness
            max_dq = float(np.max(np.abs(dq)))
            if max_dq > 0.35:
                dq *= 0.35 / max_dq

            q = np.clip(q + dq, Q_MIN + 0.02, Q_MAX - 0.02)

        self.q = q
        final_fk = self.forward_kinematics(q)
        return q.copy(), final_fk
