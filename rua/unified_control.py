"""Unified continuous-control facade for all Kinesis embodiments."""

from __future__ import annotations

from typing import Any, Dict, List

from .system012 import ContinuousExecutor, JointSafety
from .dynamics_backends import MuJoCoBackend


class UnifiedControlManager:
    """Expose one observation/action contract while retaining device adapters."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.executors = {
            "franka": ContinuousExecutor("franka", 7, JointSafety([-3.2] * 7, [3.2] * 7)),
            "microduck": ContinuousExecutor("microduck", len(runtime.desktop_robot.JOINT_NAMES), JointSafety([x[0] for x in runtime.desktop_robot.JOINT_LIMITS], [x[1] for x in runtime.desktop_robot.JOINT_LIMITS])),
            "quadruped": ContinuousExecutor("quadruped", 12, JointSafety([-2.5] * 12, [2.5] * 12)),
            "dexhand": ContinuousExecutor("dexhand", 6, JointSafety([0.0] * 6, [1.0] * 6)),
        }
        self.dynamics: Dict[str, Any] = {}

    def load_mujoco(self, embodiment: str, model_path: str) -> Dict[str, Any]:
        try:
            backend = MuJoCoBackend(model_path)
            self.dynamics[str(embodiment).lower()] = backend
            return {"ok": True, "embodiment": embodiment, "backend": backend.name, "joint_count": backend.joint_count}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "embodiment": embodiment}

    def spaces(self) -> Dict[str, Any]:
        return {
            "franka": {"joint_count": 7, "modes": ["joint_position", "joint_velocity", "torque"], "dt": 0.02},
            "microduck": {"joint_count": len(self.runtime.desktop_robot.JOINT_NAMES), "joint_names": list(self.runtime.desktop_robot.JOINT_NAMES), "modes": ["joint_position", "joint_velocity", "torque"], "dt": 0.02},
            "quadruped": {"joint_count": 12, "joint_names": [f"joint_{i}" for i in range(12)], "modes": ["joint_position", "joint_velocity", "torque"], "dt": 0.01},
            "dexhand": {"joint_count": 6, "joint_names": list(self.runtime.dexhand.get_state().get("joint_names", [])), "modes": ["joint_position", "joint_velocity", "torque"], "dt": 0.01},
        }

    def observe(self) -> Dict[str, Any]:
        return {
            "franka": self.runtime.env.get_observation(),
            "microduck": self.runtime.desktop_robot.get_state(),
            "quadruped": self.runtime.quadruped.get_state(),
            "dexhand": self.runtime.dexhand.get_state(),
        }

    def step(self, embodiment: str, action: Dict[str, Any]) -> Dict[str, Any]:
        name = str(embodiment).lower()
        if name in self.executors and str(action.get("action", action.get("control_mode", ""))) in {"joint_position", "joint_velocity", "torque"}:
            try:
                action = self.executors[name].validate_and_project(action)
            except ValueError as exc:
                return {"ok": False, "error": str(exc), "executor": self.executors[name].status()}
        mode = str(action.get("control_mode", action.get("action", "")))
        if mode in {"joint_position", "joint_velocity", "torque"}:
            action = dict(action)
            action["action"] = mode
        backend = self.dynamics.get(name)
        if backend is not None:
            mode = str(action.get("control_mode", action.get("action", "joint_position")))
            key = {"joint_position": "q_target", "joint_velocity": "qdot", "torque": "torque"}.get(mode, "values")
            raw = action.get(key, action.get("values"))
            if not isinstance(raw, list):
                return {"ok": False, "error": "missing_dynamics_action_vector"}
            obs = backend.step(mode, [float(v) for v in raw], float(action.get("dt", 0.02)))
            return {"ok": True, "embodiment": name, "backend": backend.name, "observation": obs}
        if name == "microduck":
            return self.runtime.desktop_robot.apply_command(action, scene_objects=self.runtime.env.objects, arm_ee_pos=self.runtime.env.ee_pos)
        if name == "franka":
            mode = str(action.get("control_mode", action.get("action", "joint_position")))
            values = action.get("values", action.get("q_target", action.get("joint_position")))
            if not isinstance(values, list) or len(values) != 7:
                return {"ok": False, "error": "expected_7d_franka_joint_vector"}
            clipped = [max(-3.2, min(3.2, float(v))) for v in values]
            self.runtime.env.joint_angles = clipped
            return {"ok": True, "embodiment": "franka", "control_mode": mode, "joint_angles": clipped}
        if name == "quadruped":
            values = action.get("values", action.get("q_target", action.get("joints_12")))
            if not isinstance(values, list) or len(values) != 12:
                return {"ok": False, "error": "expected_12d_quadruped_joint_vector"}
            if self.runtime.quadruped.driver is not None:
                return {"ok": False, "error": "raw_quadruped_control_requires_simulation_driver"}
            self.runtime.quadruped.joints_12 = [max(-2.5, min(2.5, float(v))) for v in values]
            self.runtime.quadruped.active_behavior = "joint_control"
            return {"ok": True, "embodiment": "quadruped", "joint_state": list(self.runtime.quadruped.joints_12)}
        if name == "dexhand":
            values = action.get("values", action.get("q_target"))
            if not isinstance(values, list) or len(values) != 6:
                return {"ok": False, "error": "expected_6d_dexhand_joint_vector"}
            if self.runtime.dexhand.driver is not None:
                return {"ok": False, "error": "raw_dexhand_control_requires_simulation_driver"}
            self.runtime.dexhand.targets = [max(0.0, min(1.0, float(v))) for v in values]
            self.runtime.dexhand.gesture = "custom"
            return {"ok": True, "embodiment": "dexhand", "joint_state": list(self.runtime.dexhand.targets)}
        return {"ok": False, "error": "unknown_embodiment", "embodiment": embodiment}

    def executor_status(self) -> Dict[str, Any]:
        return {name: executor.status() for name, executor in self.executors.items()}
