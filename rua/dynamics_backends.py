"""Optional real dynamics backends.

MuJoCo is loaded lazily so the base Kinesis installation remains usable on
machines without a simulator. A robot-specific XML is required for genuine
joint dynamics. Render meshes alone are intentionally rejected.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional


class DynamicsBackend:
    name = "abstract"

    def reset(self) -> Dict[str, Any]:
        raise NotImplementedError

    def step(self, mode: str, values: List[float], dt: float) -> Dict[str, Any]:
        raise NotImplementedError


class MuJoCoBackend(DynamicsBackend):
    name = "mujoco"

    def __init__(self, model_path: str | Path) -> None:
        try:
            import mujoco  # type: ignore
        except ImportError as exc:
            raise RuntimeError("MuJoCo 未安装，请执行 pip install mujoco") from exc
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(str(path))
        self.mujoco = mujoco
        self.model_path = str(path)
        self.model = mujoco.MjModel.from_xml_path(self.model_path)
        self.data = mujoco.MjData(self.model)

    @property
    def joint_count(self) -> int:
        return int(self.model.nq)

    def reset(self) -> Dict[str, Any]:
        self.mujoco.mj_resetData(self.model, self.data)
        return self.observe()

    def step(self, mode: str, values: List[float], dt: float) -> Dict[str, Any]:
        if len(values) != self.joint_count:
            raise ValueError(f"MuJoCo expects {self.joint_count} values, got {len(values)}")
        old_timestep = self.model.opt.timestep
        self.model.opt.timestep = max(1e-4, float(dt))
        try:
            if mode == "joint_position":
                self.data.ctrl[: min(self.model.nu, len(values))] = values[: self.model.nu]
            elif mode == "joint_velocity":
                self.data.qvel[: min(self.model.nv, len(values))] = values[: self.model.nv]
            elif mode == "torque":
                self.data.qfrc_applied[: min(self.model.nv, len(values))] = values[: self.model.nv]
            else:
                raise ValueError(f"unsupported MuJoCo mode: {mode}")
            self.mujoco.mj_step(self.model, self.data)
        finally:
            self.model.opt.timestep = old_timestep
        return self.observe()

    def observe(self) -> Dict[str, Any]:
        return {
            "backend": self.name,
            "model_path": self.model_path,
            "time": float(self.data.time),
            "qpos": self.data.qpos.tolist(),
            "qvel": self.data.qvel.tolist(),
            "qacc": self.data.qacc.tolist(),
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nu": int(self.model.nu),
        }
