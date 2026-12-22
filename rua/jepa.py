"""Action-Conditioned JEPA World Model & Vectorized Latent-Space CEM MPC.

Implements a real, runnable Joint-Embedding Predictive Architecture inspired by V-JEPA 2-AC:
  - Context Encoder E_theta(s_t) -> z_t in R^D and EMA Target Encoder E_theta_bar(s_t)
  - Action-Conditioned Latent Predictor P_phi(z_t, a_t) -> z_hat_{t+1} (no pixel decoding)
  - Online self-supervised latent prediction-error learning & Surprise E_t anomaly detection
  - Vectorized Cross-Entropy Method (CEM) MPC planning in latent space with obstacle avoidance
  - Real-time 2D latent manifold projection & 3D imagined rollout telemetry for live inspection
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import JEPAConfig
from .world_mpc import rerank

CANONICAL_OBJECTS = [
    "red_mug",
    "blue_cube",
    "green_bottle",
    "yellow_glass",
    "orange_apple",
]


@dataclass
class JEPAPlanResult:
    action: List[float]  # [dx, dy, dz, dg]
    best_cost: float
    trajectory_score: float  # 0..100 latent trajectory safety/quality score
    collision_risk: float  # 0..1
    planning_ms: float
    elite_3d_path: List[List[float]]
    candidate_3d_paths: List[Dict[str, Any]]
    latent_2d_current: List[float]
    latent_2d_goal: List[float]
    latent_2d_rollout: List[List[float]]
    latent_goal_dist: float


@dataclass
class JEPAStepMetrics:
    surprise: float = 0.0
    surprise_ema: float = 0.0
    surprise_spike: bool = False
    raw_spike: bool = False
    online_loss: float = 0.0
    visual_mpc: dict = field(default_factory=dict)
    update_steps: int = 0
    latent_norm: float = 0.0
    trajectory_score: float = 100.0
    collision_risk: float = 0.0
    planning_ms: float = 0.0
    latent_goal_dist: float = 0.0
    latent_2d_current: List[float] = field(default_factory=lambda: [0.0, 0.0])
    latent_2d_goal: List[float] = field(default_factory=lambda: [0.0, 0.0])
    latent_2d_rollout: List[List[float]] = field(default_factory=list)
    elite_3d_path: List[List[float]] = field(default_factory=list)
    candidate_3d_paths: List[Dict[str, Any]] = field(default_factory=list)
    surprise_history: List[float] = field(default_factory=list)
    cost_history: List[float] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "surprise": round(self.surprise, 4),
            "surprise_ema": round(self.surprise_ema, 4),
            "surprise_spike": self.surprise_spike,
            "online_loss": round(self.online_loss, 5),
            "update_steps": self.update_steps,
            "visual_mpc": self.visual_mpc,
            "latent_norm": round(self.latent_norm, 3),
            "trajectory_score": round(self.trajectory_score, 1),
            "collision_risk": round(self.collision_risk, 3),
            "planning_ms": round(self.planning_ms, 2),
            "latent_goal_dist": round(self.latent_goal_dist, 4),
            "latent_2d": {
                "current": [round(v, 4) for v in self.latent_2d_current],
                "goal": [round(v, 4) for v in self.latent_2d_goal],
                "rollout": [[round(v, 4) for v in pt] for pt in self.latent_2d_rollout],
            },
            "elite_3d_path": [[round(v, 4) for v in pt] for pt in self.elite_3d_path],
            "candidate_3d_paths": self.candidate_3d_paths,
            "surprise_history": [round(v, 4) for v in self.surprise_history[-80:]],
            "cost_history": [round(v, 4) for v in self.cost_history[-80:]],
        }


class ActionConditionedJEPA:
    """Self-supervised Action-Conditioned JEPA World Model + Latent CEM MPC."""

    STATE_DIM = 26
    ACTION_DIM = 4
    HIDDEN_DIM = 48

    def __init__(self, cfg: JEPAConfig, seed: int = 42) -> None:
        self.cfg = cfg
        self.world_hint = None
        self.latent_dim = cfg.latent_dim
        self.rng = np.random.default_rng(seed)

        # Build well-conditioned semi-orthogonal encoder weights so latent geometry is non-collapsing
        raw = self.rng.normal(0.0, 1.0, size=(self.latent_dim, self.STATE_DIM))
        q_mat, _ = np.linalg.qr(raw)
        # Preserve direct high-signal geometry in first 16 dims + nonlinear interaction features in remaining dims
        self.W_enc_lin = q_mat[: self.latent_dim, : self.STATE_DIM].astype(np.float64)
        self.W_enc_nl = self.rng.normal(0.0, 0.22, size=(self.latent_dim, self.STATE_DIM))
        self.b_enc = np.zeros(self.latent_dim, dtype=np.float64)

        # EMA Target Encoder E_theta_bar (stops collapse via stop-gradient target)
        self.W_tgt_lin = self.W_enc_lin.copy()
        self.W_tgt_nl = self.W_enc_nl.copy()
        self.b_tgt = self.b_enc.copy()
        self.ema_decay = 0.985

        # Action-Conditioned Residual Predictor P_phi(z_t, a_t) -> z_hat_{t+1}
        # z_hat = z + W_phys @ a + W2 @ tanh(Wz @ z + Wa @ a + b1)
        self.W_phys = np.zeros((self.latent_dim, self.ACTION_DIM), dtype=np.float64)
        self.Wz = self.rng.normal(0.0, 0.08, size=(self.HIDDEN_DIM, self.latent_dim))
        self.Wa = self.rng.normal(0.0, 0.15, size=(self.HIDDEN_DIM, self.ACTION_DIM))
        self.b1 = np.zeros(self.HIDDEN_DIM, dtype=np.float64)
        self.W2 = self.rng.normal(0.0, 0.03, size=(self.latent_dim, self.HIDDEN_DIM))

        # Linear readout probe from latent space z -> 3D EE pos [x, y, z] (trained self-supervised)
        self.W_probe = np.zeros((3, self.latent_dim), dtype=np.float64)

        # Fixed 2D visual projection basis for latent manifold UI (emphasizing EE & object subspace)
        proj_raw = np.zeros((2, self.latent_dim), dtype=np.float64)
        # Project along encoder columns corresponding to x, y, z + object features
        proj_raw[0] = self.W_enc_lin[:, 0] + 0.35 * self.W_enc_lin[:, 5] + 0.25 * self.W_enc_lin[:, 8]
        proj_raw[1] = self.W_enc_lin[:, 1] + 0.55 * self.W_enc_lin[:, 2] + 0.25 * self.W_enc_lin[:, 6]
        proj_raw[0] /= max(np.linalg.norm(proj_raw[0]), 1e-6)
        proj_raw[1] -= np.dot(proj_raw[1], proj_raw[0]) * proj_raw[0]
        proj_raw[1] /= max(np.linalg.norm(proj_raw[1]), 1e-6)
        self.W_vis2d = proj_raw

        # Temporal tracking for surprise computation
        self._last_pred_z: Optional[np.ndarray] = None
        self._last_z: Optional[np.ndarray] = None
        self._last_action: Optional[np.ndarray] = None
        self._last_held_id: Optional[str] = None
        self._warm_action_mean: Optional[np.ndarray] = None
        self._spike_banner_until: float = 0.0

        self.metrics = JEPAStepMetrics()
        self._precalibrate_dynamics()

    def state_vector_from_obs(self, obs: Dict[str, Any]) -> np.ndarray:
        """Convert structured multimodal embodiment observation into a fixed-length vector."""
        vec = np.zeros(self.STATE_DIM, dtype=np.float64)
        robot = obs["robot"]
        ee = robot["ee_pos"]
        vec[0:3] = [ee[0] * 1.8, ee[1] * 2.2, ee[2] * 2.0]
        vec[3] = float(robot["gripper"])
        vec[4] = 1.0 if robot.get("held_object") else 0.0

        objects = obs["objects"]
        held_id = robot.get("held_object")
        for idx, oid in enumerate(CANONICAL_OBJECTS):
            if oid in objects:
                p = objects[oid]["pos"]
                base = 5 + idx * 3
                if oid == held_id:
                    # Egocentric in-hand relative encoding: zero spurious surprise during smooth carry,
                    # instant high surprise if object slips or is knocked out of gripper!
                    vec[base : base + 3] = [
                        (p[0] - ee[0]) * 1.5,
                        (p[1] - ee[1]) * 1.8,
                        (p[2] - ee[2]) * 1.8,
                    ]
                else:
                    vec[base : base + 3] = [p[0] * 1.5, p[1] * 1.8, p[2] * 1.8]

        obstacle = obs.get("obstacle", {})
        if obstacle.get("active"):
            op = obstacle["pos"]
            vec[20:23] = [op[0] * 1.5, op[1] * 1.8, op[2] * 1.8]
            vec[23] = 1.0
            vec[24] = float(obstacle.get("radius", 0.075)) * 4.0
        else:
            vec[20:23] = [0.0, 0.0, 2.0]
            vec[23] = 0.0
            vec[24] = 0.0
        vec[25] = float(robot.get("grip_force", 0.0))
        return vec

    def encode_context(self, s: np.ndarray) -> np.ndarray:
        """Context encoder E_theta(s) -> z in R^D."""
        lin = s @ self.W_enc_lin.T
        nl = 0.18 * np.tanh(s @ self.W_enc_nl.T + self.b_enc)
        return lin + nl

    def encode_target(self, s: np.ndarray) -> np.ndarray:
        """EMA Target encoder E_theta_bar(s) -> z_bar in R^D."""
        lin = s @ self.W_tgt_lin.T
        nl = 0.18 * np.tanh(s @ self.W_tgt_nl.T + self.b_tgt)
        return lin + nl

    def predict_next(self, z: np.ndarray, a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Action-conditioned latent predictor P_phi(z, a) -> (z_hat, hidden).

        Supports both single vectors (D,), (4,) and batched arrays (K, D), (K, 4).
        """
        h = np.tanh(z @ self.Wz.T + a @ self.Wa.T + self.b1)
        dz = a @ self.W_phys.T + h @ self.W2.T
        return z + dz, h

    def _precalibrate_dynamics(self) -> None:
        """Fast self-supervised dynamics pre-calibration (mirrors V-JEPA 2-AC robot post-training).

        Fits linear+residual latent transitions & latent->3D readout probe using synthetic
        action-state transitions in ~10ms on CPU so MPC is accurate from frame 0.
        """
        n_samples = 240
        S_t = np.zeros((n_samples, self.STATE_DIM), dtype=np.float64)
        S_next = np.zeros((n_samples, self.STATE_DIM), dtype=np.float64)
        A = np.zeros((n_samples, self.ACTION_DIM), dtype=np.float64)
        EE_pos = np.zeros((n_samples, 3), dtype=np.float64)

        for i in range(n_samples):
            ee = np.array([
                self.rng.uniform(-0.45, 0.45),
                self.rng.uniform(-0.28, 0.28),
                self.rng.uniform(0.06, 0.46),
            ])
            grip = self.rng.uniform(0.0, 1.0)
            held = 1.0 if (grip < 0.35 and i % 3 == 0) else 0.0
            a = np.array([
                self.rng.uniform(-0.04, 0.04),
                self.rng.uniform(-0.04, 0.04),
                self.rng.uniform(-0.04, 0.04),
                self.rng.uniform(-0.15, 0.15),
            ])
            s = np.zeros(self.STATE_DIM, dtype=np.float64)
            s[0:3] = [ee[0] * 1.8, ee[1] * 2.2, ee[2] * 2.0]
            s[3] = grip
            s[4] = held
            for j in range(5):
                s[5 + j * 3 : 8 + j * 3] = self.rng.uniform(-0.4, 0.4, size=3)
            s[20:23] = [0.0, 0.0, 2.0]

            s2 = s.copy()
            ee2 = np.clip(ee + a[:3], [-0.52, -0.32, 0.045], [0.52, 0.32, 0.52])
            s2[0:3] = [ee2[0] * 1.8, ee2[1] * 2.2, ee2[2] * 2.0]
            s2[3] = float(np.clip(grip + a[3] * 0.15, 0.0, 1.0))

            S_t[i] = s
            S_next[i] = s2
            A[i] = a
            EE_pos[i] = ee

        Z_t = self.encode_context(S_t)
        Z_next = self.encode_target(S_next)
        dZ = Z_next - Z_t

        # Ridge regression fit for primary action Jacobian W_phys
        reg = 1e-4 * np.eye(self.ACTION_DIM)
        self.W_phys = np.linalg.solve(A.T @ A + reg, A.T @ dZ).T
        self._W_phys_anchor = self.W_phys.copy()

        # Ridge regression fit for latent -> 3D EE readout probe
        reg_z = 1e-3 * np.eye(self.latent_dim)
        self.W_probe = np.linalg.solve(Z_t.T @ Z_t + reg_z, Z_t.T @ EE_pos).T

        # Short self-supervised residual refinement
        for _ in range(25):
            z_pred, h = self.predict_next(Z_t, A)
            err = z_pred - Z_next
            grad_W2 = (err.T @ h) / n_samples
            self.W2 -= 0.08 * np.clip(grad_W2, -0.5, 0.5)

    def predict_tcp(self, before, action):
        """One-step Cartesian readout with the same origin correction as CEM."""
        z = self.encode_context(self.state_vector_from_obs(before))
        future, _ = self.predict_next(z, np.asarray(action, dtype=np.float64))
        return (np.asarray(before["robot"]["ee_pos"]) + self.W_probe @ (future-z)).tolist()

    def shadow_score(self, before, action, after):
        """Score the observed transition with pre-update weights, without sampling or learning."""
        z = self.encode_context(self.state_vector_from_obs(before))
        predicted, _ = self.predict_next(z, np.asarray(action, dtype=np.float64))
        target = self.encode_target(self.state_vector_from_obs(after))
        return {"latent_rmse": float(np.sqrt(np.mean((predicted-target)**2))),
                "visual": dict(self.metrics.visual_mpc)}

    def observe_and_learn(self, obs: Dict[str, Any], executed_action: Optional[List[float]] = None) -> Dict[str, Any]:
        """Compute current latent z_t, measure JEPA Surprise E_t, and run 1 online SGD step."""
        s_t = self.state_vector_from_obs(obs)
        z_t = self.encode_context(s_t)
        z_bar_t = self.encode_target(s_t)
        self.metrics.latent_norm = float(np.linalg.norm(z_t))
        self.metrics.latent_2d_current = (self.W_vis2d @ z_t).tolist()

        surprise = 0.0
        spike = False
        curr_held = obs["robot"].get("held_object")
        intentional_grasp_switch = (
            curr_held != self._last_held_id
            and not obs["robot"].get("slip_event", False)
            and executed_action is not None
            and abs(executed_action[3]) > 0.15
        )
        if self._last_pred_z is not None and self._last_z is not None and self._last_action is not None:
            diff = self._last_pred_z - z_bar_t
            surprise = float(np.sqrt(np.mean(diff ** 2)) * 4.5)
            if intentional_grasp_switch:
                surprise *= 0.15
            # Spike if surprise exceeds configured threshold (e.g., object teleported / obstacle appeared / slip)
            spike = surprise > self.cfg.surprise_threshold

            # Online self-supervised predictor update (clipped + anchored for drift-free stability)
            lr = self.cfg.online_learning_rate
            if not spike:
                z_pred, h = self.predict_next(self._last_z, self._last_action)
                err = np.clip(z_pred - z_bar_t, -0.35, 0.35)
                self.W2 -= (lr * 0.25) * np.outer(err, h)
                self.W2 *= 0.999  # gentle weight decay prevents latent drift
                self.W_phys -= (lr * 0.04) * np.outer(err, self._last_action)
                self.W_phys = 0.995 * self.W_phys + 0.005 * self._W_phys_anchor

                # EMA update for target encoder
                d = self.ema_decay
                self.W_tgt_lin = d * self.W_tgt_lin + (1.0 - d) * self.W_enc_lin
                self.W_tgt_nl = d * self.W_tgt_nl + (1.0 - d) * self.W_enc_nl

                self.metrics.online_loss = float(np.mean(err ** 2))
                self.metrics.update_steps += 1

        self.metrics.surprise = surprise
        self.metrics.surprise_ema = 0.82 * self.metrics.surprise_ema + 0.18 * surprise
        self.metrics.raw_spike = spike
        if spike:
            self._spike_banner_until = time.time() + 1.6
        self.metrics.surprise_spike = spike or (time.time() < self._spike_banner_until)
        self.metrics.surprise_history.append(surprise)
        if len(self.metrics.surprise_history) > 120:
            self.metrics.surprise_history = self.metrics.surprise_history[-120:]

        # Store prediction for next frame
        if executed_action is not None:
            a_vec = np.array(executed_action[:4], dtype=np.float64)
            z_pred_next, _ = self.predict_next(z_t, a_vec)
            self._last_pred_z = z_pred_next
            self._last_z = z_t
            self._last_action = a_vec
        else:
            self._last_pred_z = z_t.copy()
            self._last_z = z_t
            self._last_action = np.zeros(self.ACTION_DIM, dtype=np.float64)

        self._last_held_id = curr_held
        return {
            "surprise": surprise,
            "spike": spike,
            "z_2d": self.metrics.latent_2d_current,
        }

    def build_goal_latent(
        self,
        obs: Dict[str, Any],
        target_ee_pos: List[float],
        target_gripper: float,
    ) -> np.ndarray:
        """Synthesize target observation embedding z_goal = E_theta_bar(s_goal)."""
        s_goal = self.state_vector_from_obs(obs)
        s_goal[0:3] = [
            target_ee_pos[0] * 1.8,
            target_ee_pos[1] * 2.2,
            target_ee_pos[2] * 2.0,
        ]
        s_goal[3] = float(target_gripper)
        return self.encode_target(s_goal)

    def plan_action(
        self,
        obs: Dict[str, Any],
        target_ee_pos: List[float],
        target_gripper: float,
        dt: float = 0.04,
    ) -> JEPAPlanResult:
        """Run vectorized CEM Model-Predictive Control in JEPA latent space."""
        t0 = time.perf_counter()

        s_curr = self.state_vector_from_obs(obs)
        z_curr = self.encode_context(s_curr)
        z_goal = self.build_goal_latent(obs, target_ee_pos, target_gripper)

        K = max(16, int(self.cfg.cem_samples))
        elites_n = max(4, min(K // 2, int(self.cfg.cem_elites)))
        H = max(3, int(self.cfg.horizon))
        iters = max(1, int(self.cfg.cem_iterations))

        ee_curr = np.array(obs["robot"]["ee_pos"], dtype=np.float64)
        ee_goal = np.array(target_ee_pos, dtype=np.float64)
        grip_curr = float(obs["robot"]["gripper"])

        max_step = 0.52 * dt  # physical max step per control tick (~0.0208m at 25Hz)
        # Horizon macro-step for lookahead planning
        macro_step = max_step * 1.35

        # Smart warm-start pointing directly toward goal at crisp speed
        dir_vec = ee_goal - ee_curr
        dist_3d = float(np.linalg.norm(dir_vec))
        unit_dir = dir_vec / max(dist_3d, 1e-6)
        init_grip = float(np.clip((target_gripper - grip_curr) * 2.5, -1.0, 1.0))

        mean = np.zeros((H, self.ACTION_DIM), dtype=np.float64)
        rem = dist_3d
        for h_i in range(H):
            step_mag = min(macro_step, rem)
            mean[h_i, :3] = unit_dir * step_mag
            rem = max(0.0, rem - step_mag)
        mean[:, 3] = init_grip
        if self._warm_action_mean is not None and self._warm_action_mean.shape == mean.shape:
            mean = 0.65 * mean + 0.35 * np.vstack([self._warm_action_mean[1:], self._warm_action_mean[-1:]])

        std = np.full((H, self.ACTION_DIM), macro_step * 0.85, dtype=np.float64)
        std[:, 3] = 0.12

        # Build unified dynamic obstacle list (supports velocity-extrapolated spheres + companion cylinders like Microduck)
        dyn_obs_raw = obs.get("dynamic_obstacles")
        dyn_obstacles: List[Dict[str, Any]] = []
        if isinstance(dyn_obs_raw, list) and dyn_obs_raw:
            for item in dyn_obs_raw:
                if not item.get("active", True):
                    continue
                dyn_obstacles.append(
                    {
                        "pos": np.array(item.get("pos", [0.0, 0.0, 2.0]), dtype=np.float64),
                        "vel": np.array(item.get("vel", [0.0, 0.0, 0.0]), dtype=np.float64),
                        "radius": float(item.get("radius", 0.075)),
                        "margin": float(item.get("margin", 0.088)),
                        "shape": str(item.get("shape", "sphere")),
                        "z_min": float(item.get("z_min", 0.0)),
                        "z_max": float(item.get("z_max", 0.275)),
                        "weight_scale": float(item.get("weight_scale", 1.0)),
                    }
                )
        else:
            obstacle = obs.get("obstacle", {})
            if bool(obstacle.get("active", False)):
                dyn_obstacles.append(
                    {
                        "pos": np.array(obstacle.get("pos", [0.0, 0.0, 2.0]), dtype=np.float64),
                        "vel": np.array(obstacle.get("vel", [0.0, 0.0, 0.0]), dtype=np.float64),
                        "radius": float(obstacle.get("radius", 0.075)),
                        "margin": 0.088,
                        "shape": "sphere",
                        "z_min": 0.0,
                        "z_max": 0.50,
                        "weight_scale": 1.0,
                    }
                )
        obs_active = len(dyn_obstacles) > 0
        dt_macro = dt * 1.35

        best_actions = mean.copy()
        best_cost = 1e9
        final_costs = np.zeros(K, dtype=np.float64)
        final_paths_3d = np.zeros((K, H + 1, 3), dtype=np.float64)
        final_z_trajs = np.zeros((K, H + 1, self.latent_dim), dtype=np.float64)
        final_coll_pen = np.zeros(K, dtype=np.float64)

        self.metrics.visual_mpc = {"applied": False, "changed": False}
        for iteration in range(iters):
            noise = self.rng.normal(0.0, 1.0, size=(K, H, self.ACTION_DIM))
            samples = mean[None, :, :] + noise * std[None, :, :]
            # Always include zero-noise mean + upward vault & lateral dodge proposals when obstacles are active
            samples[0] = mean
            if obs_active and K >= 6:
                arc_up = mean.copy()
                arc_up[: max(2, H // 2), 2] = macro_step * 0.98
                arc_up[max(2, H // 2) :, 2] = -macro_step * 0.25
                samples[1] = arc_up
                arc_left = mean.copy()
                arc_left[: H // 2, 1] = -macro_step * 0.90
                arc_left[: H // 2, 2] = np.maximum(arc_left[: H // 2, 2], macro_step * 0.45)
                samples[2] = arc_left
                arc_right = mean.copy()
                arc_right[: H // 2, 1] = macro_step * 0.90
                arc_right[: H // 2, 2] = np.maximum(arc_right[: H // 2, 2], macro_step * 0.45)
                samples[3] = arc_right
                arc_bx = mean.copy()
                arc_bx[: H // 2, 0] = -macro_step * 0.90
                arc_bx[: H // 2, 2] = np.maximum(arc_bx[: H // 2, 2], macro_step * 0.45)
                samples[4] = arc_bx
                arc_fx = mean.copy()
                arc_fx[: H // 2, 0] = macro_step * 0.90
                arc_fx[: H // 2, 2] = np.maximum(arc_fx[: H // 2, 2], macro_step * 0.45)
                samples[5] = arc_fx

            samples[:, :, :3] = np.clip(samples[:, :, :3], -macro_step, macro_step)
            samples[:, :, 3] = np.clip(samples[:, :, 3], -1.0, 1.0)

            z = np.repeat(z_curr[None, :], K, axis=0)
            z_traj = np.zeros((K, H + 1, self.latent_dim), dtype=np.float64)
            z_traj[:, 0, :] = z

            p_traj = np.zeros((K, H + 1, 3), dtype=np.float64)
            p_traj[:, 0, :] = ee_curr[None, :]
            # Keep readout calibrated to current exact EE pos to avoid probe bias
            probe_offset = ee_curr - (self.W_probe @ z_curr)

            coll_cost = np.zeros(K, dtype=np.float64)
            bound_cost = np.zeros(K, dtype=np.float64)

            for h_idx in range(H):
                a_h = samples[:, h_idx, :]
                z, _ = self.predict_next(z, a_h)
                z_traj[:, h_idx + 1, :] = z

                # Latent linear readout -> 3D point for safety boundary & obstacle potential field
                p_prev = p_traj[:, h_idx, :]
                p_h = z @ self.W_probe.T + probe_offset[None, :]
                p_traj[:, h_idx + 1, :] = p_h
                p_mid = 0.5 * (p_prev + p_h)

                # Table & workspace boundary safety barrier
                low_z = np.maximum(0.0, 0.048 - p_h[:, 2])
                high_z = np.maximum(0.0, p_h[:, 2] - 0.51)
                bound_cost += 25.0 * (low_z ** 2 + high_z ** 2)

                if obs_active:
                    t_h = (h_idx + 1) * dt_macro
                    t_mid = (h_idx + 0.5) * dt_macro
                    for ob in dyn_obstacles:
                        op_h = ob["pos"] + ob["vel"] * t_h
                        op_mid = ob["pos"] + ob["vel"] * t_mid
                        # Keep extrapolated positions inside physical workspace corridor
                        op_h = np.array([
                            max(-0.46, min(0.46, float(op_h[0]))),
                            max(-0.30, min(0.30, float(op_h[1]))),
                            max(0.04, min(0.46, float(op_h[2]))),
                        ])
                        op_mid = np.array([
                            max(-0.46, min(0.46, float(op_mid[0]))),
                            max(-0.30, min(0.30, float(op_mid[1]))),
                            max(0.04, min(0.46, float(op_mid[2]))),
                        ])
                        w_obs = self.cfg.obstacle_weight * ob["weight_scale"]
                        if ob["shape"] == "cylinder":
                            # Vertical cylindrical keep-out volume (e.g., tabletop Microduck bipedal robot)
                            r_cyl = ob["radius"]
                            z_max = ob["z_max"]
                            d_xy_h = np.hypot(p_h[:, 0] - op_h[0], p_h[:, 1] - op_h[1])
                            pen_h = np.minimum(np.maximum(0.0, r_cyl - d_xy_h), np.maximum(0.0, z_max - p_h[:, 2]))
                            d_xy_m = np.hypot(p_mid[:, 0] - op_mid[0], p_mid[:, 1] - op_mid[1])
                            pen_m = np.minimum(np.maximum(0.0, r_cyl - d_xy_m), np.maximum(0.0, z_max - p_mid[:, 2]))
                            pen = np.maximum(pen_h, pen_m)
                            coll_cost += w_obs * (pen ** 2 * 160.0 + pen * 18.0)
                        else:
                            # Spherical moving obstacle with swept midpoint anti-tunneling check
                            v_spd = float(np.linalg.norm(ob["vel"][:2]))
                            r_safe = ob["radius"] + ob["margin"] + min(0.045, 0.035 * v_spd)
                            d_h = np.linalg.norm(p_h - op_h[None, :], axis=1)
                            d_m = np.linalg.norm(p_mid - op_mid[None, :], axis=1)
                            pen = np.maximum(0.0, r_safe - np.minimum(d_h, d_m))
                            coll_cost += w_obs * (pen ** 2 * 125.0 + pen * 14.0)

            # Stage + Terminal JEPA latent distance to z_goal + bias-calibrated latent-probe 3D alignment
            stage_latent_cost = 0.85 * np.mean(np.sum((z_traj[:, 1:, :] - z_goal[None, None, :]) ** 2, axis=2), axis=1)
            terminal_latent_cost = 1.25 * np.sum((z_traj[:, -1, :] - z_goal[None, :]) ** 2, axis=1)
            probe_stage_cost = 6.0 * np.mean(np.sum((p_traj[:, 1:, :] - ee_goal[None, None, :]) ** 2, axis=2), axis=1)
            probe_term_cost = 14.0 * np.sum((p_traj[:, -1, :] - ee_goal[None, :]) ** 2, axis=1)
            # Action smoothness & energy regularization (balanced for crisp convergence)
            smooth_cost = self.cfg.smoothness_weight * np.sum(samples[:, :, :3] ** 2, axis=(1, 2)) * 12.0
            jerk = np.diff(samples[:, :, :3], axis=1)
            jerk_cost = 0.01 * np.sum(jerk ** 2, axis=(1, 2)) * 12.0

            total_cost = stage_latent_cost + terminal_latent_cost + probe_stage_cost + probe_term_cost + coll_cost + bound_cost + smooth_cost + jerk_cost

            if (iteration == iters - 1 and self.world_hint is not None
                    and obs["robot"].get("state_source") == "simulation"):
                adjusted, info = rerank(
                    self.world_hint, samples, total_cost, coll_cost, bound_cost, ee_curr,
                    ee_goal, dt, self.cfg.visual_mpc_weight or (1. if self.cfg.shadow_mode else 0.), elites_n)
                if self.cfg.shadow_mode:
                    self.metrics.visual_mpc = {**info, "shadow": True,
                        "would_apply": info["applied"], "would_change": info["changed"],
                        "applied": False, "changed": False}
                else:
                    total_cost, self.metrics.visual_mpc = adjusted, info
            elite_idx = np.argsort(total_cost)[:elites_n]
            elite_samples = samples[elite_idx]
            mean = 0.72 * np.mean(elite_samples, axis=0) + 0.28 * mean
            std = np.maximum(
                np.array([0.002, 0.002, 0.002, 0.02]),
                0.75 * np.std(elite_samples, axis=0) + 0.25 * std * 0.7,
            )

            best_idx = int(elite_idx[0])
            best_actions = samples[best_idx]
            best_cost = float(total_cost[best_idx])
            final_costs = total_cost
            final_paths_3d = p_traj
            final_z_trajs = z_traj
            final_coll_pen = coll_cost

        self._warm_action_mean = mean.copy()

        # Receding-horizon: execute scaled first step of optimal latent sequence
        first_action = best_actions[0].copy()
        step_norm = float(np.linalg.norm(first_action[:3]))
        if step_norm > max_step:
            first_action[:3] *= max_step / step_norm
        # Fine snap when very close to target so robot settles cleanly without jitter (never override active obstacle dodge)
        if dist_3d < 0.018 and not (obs_active and float(final_coll_pen[np.argmin(final_costs)]) > 0.01):
            first_action[:3] = dir_vec * 0.85
        first_action[3] = float(np.clip((target_gripper - grip_curr) * 3.0, -1.0, 1.0))

        order = np.argsort(final_costs)
        best_i = int(order[0])
        elite_3d = final_paths_3d[best_i].tolist()

        # Select 9 diverse candidate rollouts (top elites + rejected collision trajectories) for 3D UI fan
        sample_indices: List[int] = list(order[:4])
        if K > 10:
            step_pick = max(1, (K - 4) // 5)
            for idx in order[4::step_pick][:5]:
                sample_indices.append(int(idx))
        candidates_ui: List[Dict[str, Any]] = []
        max_c = max(float(final_costs[order[min(K - 1, 15)]]), best_cost + 1e-4)
        for rank, idx in enumerate(sample_indices):
            c_val = float(final_costs[idx])
            coll_val = float(final_coll_pen[idx])
            candidates_ui.append(
                {
                    "rank": rank,
                    "elite": rank == 0,
                    "collision": coll_val > 0.12,
                    "cost": round(c_val, 4),
                    "norm_cost": round(min(1.0, (c_val - best_cost) / max(max_c - best_cost, 1e-4)), 3),
                    "path": [[round(v, 4) for v in pt] for pt in final_paths_3d[idx]],
                }
            )

        best_coll = float(final_coll_pen[best_i])
        collision_risk = min(1.0, best_coll / 1.8)
        # Trajectory quality score (0..100) combining latent convergence + safety clearance
        latent_dist_now = float(np.linalg.norm(z_curr - z_goal))
        latent_dist_end = float(np.linalg.norm(final_z_trajs[best_i, -1] - z_goal))
        progress_ratio = max(0.0, min(1.0, 1.0 - latent_dist_end / max(latent_dist_now + 0.15, 0.25)))
        traj_score = max(5.0, min(100.0, 62.0 + 38.0 * progress_ratio - 48.0 * collision_risk))

        # 2D Latent Manifold projection
        z_2d_curr = (self.W_vis2d @ z_curr).tolist()
        z_2d_goal = (self.W_vis2d @ z_goal).tolist()
        z_2d_rollout = (final_z_trajs[best_i] @ self.W_vis2d.T).tolist()

        planning_ms = (time.perf_counter() - t0) * 1000.0

        # Update metrics snapshot
        self.metrics.trajectory_score = traj_score
        self.metrics.collision_risk = collision_risk
        self.metrics.planning_ms = planning_ms
        self.metrics.latent_goal_dist = latent_dist_now
        self.metrics.latent_2d_current = z_2d_curr
        self.metrics.latent_2d_goal = z_2d_goal
        self.metrics.latent_2d_rollout = z_2d_rollout
        self.metrics.elite_3d_path = elite_3d
        self.metrics.candidate_3d_paths = candidates_ui
        self.metrics.cost_history.append(best_cost)
        if len(self.metrics.cost_history) > 120:
            self.metrics.cost_history = self.metrics.cost_history[-120:]

        return JEPAPlanResult(
            action=first_action.tolist(),
            best_cost=best_cost,
            trajectory_score=traj_score,
            collision_risk=collision_risk,
            planning_ms=planning_ms,
            elite_3d_path=elite_3d,
            candidate_3d_paths=candidates_ui,
            latent_2d_current=z_2d_curr,
            latent_2d_goal=z_2d_goal,
            latent_2d_rollout=z_2d_rollout,
            latent_goal_dist=latent_dist_now,
        )

    def simulate_hypothetical_rollout(
        self,
        obs: Dict[str, Any],
        target_ee_pos: List[float],
        target_gripper: float,
    ) -> Dict[str, Any]:
        """Tool-callable JEPA lookahead simulation for Agent Slow-Loop safety verification."""
        res = self.plan_action(obs, target_ee_pos, target_gripper)
        return {
            "trajectory_score": round(res.trajectory_score, 1),
            "collision_risk": round(res.collision_risk, 3),
            "latent_goal_dist": round(res.latent_goal_dist, 4),
            "planning_ms": round(res.planning_ms, 2),
            "safe": res.collision_risk < 0.25,
        }
