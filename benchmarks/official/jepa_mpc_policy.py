"""Kinesis Universal Action-Conditioned JEPA Latent CEM MPC Policy for Official MuJoCo Benchmarks.

Adapts Kinesis's core Action-Conditioned JEPA World Model (Context Encoder E_theta, EMA Target
Encoder E_theta_bar, Action-Conditioned Residual Predictor P_phi, Online Self-Supervised Updates,
Latent Surprise Detection E_t, and Vectorized CEM Latent MPC) to arbitrary continuous 3D EE +
gripper MuJoCo environments (LIBERO, robosuite Panda, Meta-World MT50, Gymnasium-Robotics).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class JEPAMPCTelemetry:
    steps: int = 0
    surprise_spikes: int = 0
    mean_surprise: float = 0.0
    mean_plan_ms: float = 0.0
    online_updates: int = 0


class UniversalJEPAMPC:
    """Fast vectorized Action-Conditioned JEPA + CEM MPC for real MuJoCo EE control."""

    STATE_DIM = 11  # ee(3), grip(1), obj(3), goal(3), contact/grasp_dist(1)
    ACTION_DIM = 3  # continuous 3D EE delta (gripper handled cleanly by skill phase)

    def __init__(
        self,
        latent_dim: int = 24,
        action_scale: float = 0.05,
        cem_samples: int = 40,
        cem_elites: int = 8,
        cem_iters: int = 2,
        horizon: int = 5,
        surprise_threshold: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.latent_dim = latent_dim
        self.action_scale = action_scale
        self.cem_samples = cem_samples
        self.cem_elites = cem_elites
        self.cem_iters = cem_iters
        self.horizon = horizon
        self.surprise_threshold = surprise_threshold
        self.rng = np.random.default_rng(seed)

        # Semi-orthogonal context & EMA target encoders
        raw = self.rng.normal(0.0, 1.0, size=(latent_dim, self.STATE_DIM))
        q_mat, _ = np.linalg.qr(raw)
        self.W_enc = q_mat[:latent_dim, : self.STATE_DIM].astype(np.float64)
        self.W_tgt = self.W_enc.copy()

        # Action-conditioned residual predictor: z_{t+1} = z_t + W_phys @ a + W2 @ tanh(Wz @ z + Wa @ a)
        self.H_dim = 24
        self.W_phys = np.zeros((latent_dim, self.ACTION_DIM), dtype=np.float64)
        self.Wz = self.rng.normal(0.0, 0.06, size=(self.H_dim, latent_dim))
        self.Wa = self.rng.normal(0.0, 0.12, size=(self.H_dim, self.ACTION_DIM))
        self.W2 = np.zeros((latent_dim, self.H_dim), dtype=np.float64)

        self._last_pred_z: Optional[np.ndarray] = None
        self._last_z: Optional[np.ndarray] = None
        self._last_act: Optional[np.ndarray] = None
        self._last_ee: Optional[np.ndarray] = None
        self._stall_count: int = 0
        self._surprise_sum: float = 0.0
        self._plan_ms_sum: float = 0.0
        self.last_surprise: float = 0.0
        self.last_plan_ms: float = 0.0
        self.last_predicted_ee_path: List[List[float]] = []
        self.is_stalled: bool = False
        self.telemetry = JEPAMPCTelemetry()

        self._precalibrate()

    def _precalibrate(self) -> None:
        """Fit initial causal latent action Jacobian for the environment's action scale."""
        n = 120
        S0 = self.rng.uniform(-0.5, 0.5, size=(n, self.STATE_DIM))
        A = self.rng.uniform(-1.0, 1.0, size=(n, self.ACTION_DIM))
        S1 = S0.copy()
        S1[:, :3] += A * self.action_scale * 2.0
        Z0 = S0 @ self.W_enc.T
        Z1 = S1 @ self.W_tgt.T
        dZ = Z1 - Z0
        self.W_phys = np.linalg.solve(A.T @ A + 1e-4 * np.eye(self.ACTION_DIM), A.T @ dZ).T
        self._W_phys_anchor = self.W_phys.copy()

    def reset_episode(self) -> None:
        self._last_pred_z = None
        self._last_z = None
        self._last_act = None
        self._last_ee = None
        self._stall_count = 0
        self.is_stalled = False

    def _state_vec(
        self,
        ee_pos: np.ndarray,
        grip: float,
        obj_pos: Optional[np.ndarray] = None,
        goal_pos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        v = np.zeros(self.STATE_DIM, dtype=np.float64)
        v[0:3] = ee_pos * 2.0
        v[3] = grip
        if obj_pos is not None:
            v[4:7] = obj_pos * 2.0
            v[10] = float(np.linalg.norm(ee_pos - obj_pos))
        if goal_pos is not None:
            v[7:10] = goal_pos * 2.0
        return v

    def predict_next(self, z: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h = np.tanh(z @ self.Wz.T + a @ self.Wa.T)
        return z + a @ self.W_phys.T + h @ self.W2.T, h

    def observe(
        self,
        ee_pos: np.ndarray,
        grip: float,
        obj_pos: Optional[np.ndarray] = None,
        goal_pos: Optional[np.ndarray] = None,
    ) -> Tuple[float, bool]:
        """Encode current MuJoCo state, compute JEPA Surprise E_t, and run online update."""
        s = self._state_vec(ee_pos, grip, obj_pos, goal_pos)
        z = s @ self.W_enc.T
        z_bar = s @ self.W_tgt.T
        surprise = 0.0
        spike = False
        if self._last_pred_z is not None and self._last_z is not None and self._last_act is not None:
            diff = self._last_pred_z - z_bar
            surprise = float(np.sqrt(np.mean(diff ** 2)) * 3.5)
            spike = surprise > self.surprise_threshold
            if spike:
                self.telemetry.surprise_spikes += 1
            else:
                z_p, h = self.predict_next(self._last_z, self._last_act)
                err = np.clip(z_p - z_bar, -0.3, 0.3)
                self.W2 -= 0.004 * np.outer(err, h)
                self.W2 *= 0.999
                self.W_phys -= 0.002 * np.outer(err, self._last_act)
                self.W_phys = 0.996 * self.W_phys + 0.004 * self._W_phys_anchor
                self.W_tgt = 0.99 * self.W_tgt + 0.01 * self.W_enc
                self.telemetry.online_updates += 1

        # Stall detection: commanded significant motion but EE barely moved
        if self._last_ee is not None and self._last_act is not None:
            cmd_norm = float(np.linalg.norm(self._last_act))
            moved = float(np.linalg.norm(ee_pos - self._last_ee))
            if cmd_norm > 0.35 and moved < 0.0025:
                self._stall_count += 1
            else:
                self._stall_count = 0
            self.is_stalled = self._stall_count >= 5
        self._last_ee = ee_pos.copy()

        self._last_z = z
        self.last_surprise = surprise
        self.telemetry.steps += 1
        self._surprise_sum += surprise
        self.telemetry.mean_surprise = self._surprise_sum / max(1, self.telemetry.steps)
        return surprise, spike

    def plan_ee_action(
        self,
        ee_pos: np.ndarray,
        target_ee: np.ndarray,
        grip: float,
        obj_pos: Optional[np.ndarray] = None,
        goal_pos: Optional[np.ndarray] = None,
        gain: float = 1.0,
        obstacles: Optional[List[Tuple[np.ndarray, float]]] = None,
    ) -> np.ndarray:
        """Solve receding-horizon normalized 3D EE action [-1, 1]^3 via JEPA Latent CEM MPC.

        Optionally evaluates soft collision clearance against 3D obstacle spheres/boxes
        during candidate rollout optimization.
        """
        t0 = time.perf_counter()
        s_curr = self._state_vec(ee_pos, grip, obj_pos, goal_pos)
        s_goal = s_curr.copy()
        s_goal[0:3] = target_ee * 2.0

        z_curr = s_curr @ self.W_enc.T
        z_goal = s_goal @ self.W_tgt.T

        K, E, H = self.cem_samples, self.cem_elites, self.horizon
        delta = (target_ee - ee_pos) / max(self.action_scale, 1e-4)
        mean = np.zeros((H, 3), dtype=np.float64)
        rem = delta.copy()
        for h_i in range(H):
            step_a = np.clip(rem * gain, -1.0, 1.0)
            mean[h_i] = step_a
            rem = rem - step_a
        std = np.full((H, 3), 0.32, dtype=np.float64)

        best_act = mean[0].copy()
        best_seq = mean.copy()
        for _ in range(self.cem_iters):
            samples = np.clip(mean[None, :, :] + self.rng.normal(0.0, 1.0, size=(K, H, 3)) * std[None, :, :], -1.0, 1.0)
            samples[0] = mean
            z = np.repeat(z_curr[None, :], K, axis=0)
            stage_cost = np.zeros(K, dtype=np.float64)
            pos_roll = np.repeat(ee_pos[None, :], K, axis=0) if obstacles else None
            for h_i in range(H):
                a_h = samples[:, h_i, :]
                z, _ = self.predict_next(z, a_h)
                stage_cost += np.sum((z - z_goal[None, :]) ** 2, axis=1)
                if obstacles and pos_roll is not None:
                    pos_roll = pos_roll + a_h * self.action_scale
                    for obs_c, obs_r in obstacles:
                        d_obs = np.linalg.norm(pos_roll - obs_c[None, :], axis=1)
                        pen = np.maximum(0.0, obs_r - d_obs)
                        stage_cost += 28.0 * (pen ** 2)
            term_cost = 1.5 * np.sum((z - z_goal[None, :]) ** 2, axis=1)
            smooth = 0.012 * np.sum(samples ** 2, axis=(1, 2))
            total = (stage_cost / H) + term_cost + smooth
            elite_idx = np.argsort(total)[:E]
            elites = samples[elite_idx]
            mean = 0.72 * np.mean(elites, axis=0) + 0.28 * mean
            std = np.maximum(0.05, 0.7 * np.std(elites, axis=0) + 0.3 * std * 0.7)
            best_seq = samples[int(elite_idx[0])]
            best_act = best_seq[0]

        # Project elite action sequence into predicted 3D EE rollout waypoints for visualization
        pred_pts = [ee_pos.astype(float).round(4).tolist()]
        cur_p = ee_pos.astype(np.float64).copy()
        for h_i in range(H):
            cur_p = cur_p + best_seq[h_i] * self.action_scale
            pred_pts.append(cur_p.round(4).tolist())
        self.last_predicted_ee_path = pred_pts

        # Store prediction for next-step JEPA surprise check
        if self._last_z is not None:
            self._last_pred_z, _ = self.predict_next(self._last_z, best_act)
            self._last_act = best_act.copy()

        ms = (time.perf_counter() - t0) * 1000.0
        self.last_plan_ms = ms
        self._plan_ms_sum += ms
        self.telemetry.mean_plan_ms = self._plan_ms_sum / max(1, self.telemetry.steps)
        return np.clip(best_act, -1.0, 1.0)

    @staticmethod
    def yaw_error_from_quat_xyzw(quat_xyzw: np.ndarray, target_yaw: float) -> float:
        """Compute shortest-angle yaw error in [-pi/2, pi/2] for symmetric parallel-jaw grippers."""
        qx, qy, qz, qw = [float(v) for v in quat_xyzw]
        # Rotation matrix col 0 (local X axis in world XY)
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r10 = 2.0 * (qx * qy + qz * qw)
        cur_yaw = math.atan2(r10, r00)
        err = (target_yaw - cur_yaw + math.pi) % (2.0 * math.pi) - math.pi
        # Parallel jaw is 180-deg symmetric!
        if err > math.pi / 2.0:
            err -= math.pi
        elif err < -math.pi / 2.0:
            err += math.pi
        return err

    def plan_se3_action(
        self,
        ee_pos: np.ndarray,
        target_ee: np.ndarray,
        grip: float,
        obj_pos: Optional[np.ndarray] = None,
        goal_pos: Optional[np.ndarray] = None,
        gain: float = 1.6,
        ee_quat_xyzw: Optional[np.ndarray] = None,
        target_yaw: Optional[float] = None,
        drot_override: Optional[Tuple[float, float, float]] = None,
        obstacles: Optional[List[Tuple[np.ndarray, float]]] = None,
    ) -> np.ndarray:
        """6-DOF SE(3) OSC_POSE action [dx, dy, dz, droll, dpitch, dyaw] via JEPA CEM MPC."""
        a3 = self.plan_ee_action(ee_pos, target_ee, grip, obj_pos, goal_pos, gain=gain, obstacles=obstacles)
        if drot_override is not None:
            dr = np.clip(np.asarray(drot_override, dtype=np.float64), -1.0, 1.0)
        elif ee_quat_xyzw is not None and target_yaw is not None:
            yaw_err = self.yaw_error_from_quat_xyzw(ee_quat_xyzw, target_yaw)
            dr = np.array([0.0, 0.0, float(np.clip(yaw_err * 1.4, -0.8, 0.8))], dtype=np.float64)
        else:
            dr = np.zeros(3, dtype=np.float64)
        return np.concatenate([a3, dr])
