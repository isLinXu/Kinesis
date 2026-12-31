"""System 0/1 continuous-control primitives shared by all embodiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence


@dataclass
class JointSafety:
    lower: List[float]
    upper: List[float]
    max_velocity: float = 2.5
    max_acceleration: float = 8.0

    def project(self, values: Sequence[float], mode: str = "joint_position") -> List[float]:
        if len(values) != len(self.lower):
            raise ValueError(f"joint vector length {len(values)} != {len(self.lower)}")
        if mode == "joint_velocity":
            return [max(-self.max_velocity, min(self.max_velocity, float(v))) for v in values]
        return [max(lo, min(hi, float(v))) for v, lo, hi in zip(values, self.lower, self.upper)]


class ContinuousExecutor:
    """System 0 safety projection plus System 1 backend dispatch."""

    def __init__(self, name: str, joint_count: int, safety: JointSafety, backend: str = "kinematic_fallback") -> None:
        self.name = name
        self.joint_count = joint_count
        self.safety = safety
        self.backend = backend
        self.last_action: Dict[str, Any] = {}
        self.rejected_actions = 0

    def validate_and_project(self, action: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(action.get("control_mode", action.get("action", "joint_position")))
        key = {"joint_position": "q_target", "joint_velocity": "qdot", "torque": "torque"}.get(mode, "values")
        raw = action.get(key, action.get("values"))
        if not isinstance(raw, list) or len(raw) != self.joint_count:
            self.rejected_actions += 1
            raise ValueError(f"{self.name} expects {self.joint_count} values for {mode}")
        projected = self.safety.project(raw, mode)
        out = dict(action)
        out["control_mode"] = mode
        out[key] = projected
        out["safety_projected"] = projected != [float(x) for x in raw]
        self.last_action = out
        return out

    def status(self) -> Dict[str, Any]:
        return {"name": self.name, "joint_count": self.joint_count, "backend": self.backend, "rejected_actions": self.rejected_actions, "last_action": self.last_action}
