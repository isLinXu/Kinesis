"""Channel 4 · Unitree Quadruped Robot Dog Integration (Unitree Go2 / B2 · 12-DOF).

Supports:
  1. `unitree_go2_sim`     — Built-in 25Hz 12-DOF Unitree Go2 analytical IK & terrain-adaptive
                             locomotion twin (trot, walk, climb stairs/ramp, patrol, sit, lie down,
                             hello paw-wave, stretch, jump, 4D LiDAR L1, IMU, 28.8V battery).
  2. `unitree_go2_dds_udp` — Real-time Unitree Go2 SDK2 / CycloneDDS-to-UDP bridge
                             (`tools/hil_unitree_bridge.py`, udp://127.0.0.1:9215) with genuine
                             CRC-32 LowCmd binary frame serializer.
  3. `unitree_b2_udp`      — Heavy-duty industrial Unitree B2 preset (1.36x chassis scale &
                             industrial speed/clearance envelope).

100% additive & backward-compatible with Arm (Ch-1), Dexterous Hand (Ch-2), and Microduck (Ch-3).
"""

from __future__ import annotations

import json
import math
import socket
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .terrains import TerrainEnvironmentManager


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


# Official Unitree Go2 MJCF geometry constants (go2.xml, meters)
GO2_HIP_X = 0.1934
GO2_HIP_Y = 0.0465
GO2_HIP_OFFSET_Y = 0.0955
GO2_THIGH_LEN = 0.213
GO2_CALF_LEN = 0.213
GO2_FOOT_RADIUS = 0.022

# Exact leg order matching go2.xml & Unitree SDK2
GO2_LEG_NAMES = ("FL", "FR", "RL", "RR")
GO2_JOINT_NAMES = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)


@dataclass
class QuadrupedSafetyConfig:
    max_vx_mps: float = 0.95
    max_vy_mps: float = 0.45
    max_wz_rps: float = 1.55
    max_step_height_m: float = 0.14


def solve_go2_leg_ik(dx: float, dy: float, dz: float, is_left: bool) -> Tuple[float, float, float]:
    """Exact 3-DOF analytical inverse kinematics for one Unitree Go2 leg.

    Inputs (dx, dy, dz) are desired foot-center coordinates relative to `<leg>_hip`
    joint origin in the robot body frame (+X forward, +Y left, +Z up).
    Returns (hip_abd, thigh_pitch, calf_pitch) matching go2.xml joint axes & limits.
    """
    l_off = GO2_HIP_OFFSET_Y if is_left else -GO2_HIP_OFFSET_Y
    # 1. Abduction/hip roll in Y-Z plane (axis = +X)
    yz2 = dy * dy + dz * dz
    r_leg_plane = math.sqrt(max(1e-6, yz2 - l_off * l_off))
    hip_abd = math.atan2(dy, -dz) - math.atan2(l_off, r_leg_plane)
    hip_abd = _clamp(hip_abd, -0.85, 0.85)

    # 2. Sagittal 2-link IK (thigh & calf rotate about +Y; knee bends backward: calf < 0)
    z_sag = -r_leg_plane
    d = math.hypot(dx, z_sag)
    max_reach = GO2_THIGH_LEN + GO2_CALF_LEN - 0.015
    min_reach = 0.10
    d = _clamp(d, min_reach, max_reach)

    cos_knee = _clamp(
        (d * d - GO2_THIGH_LEN ** 2 - GO2_CALF_LEN ** 2) / (2.0 * GO2_THIGH_LEN * GO2_CALF_LEN),
        -0.995,
        0.995,
    )
    calf = -math.acos(cos_knee)  # Negative knee flexion per go2.xml range [-2.72, -0.84]
    calf = _clamp(calf, -2.65, -0.84)

    # Angle from -Z toward -X (since +thigh rotates -Z toward -X by right-hand rule around +Y!)
    alpha = math.atan2(-dx, -z_sag)
    beta = math.acos(
        _clamp(
            (d * d + GO2_THIGH_LEN ** 2 - GO2_CALF_LEN ** 2) / (2.0 * GO2_THIGH_LEN * d),
            -0.995,
            0.995,
        )
    )
    thigh = _clamp(alpha + beta, -1.45, 3.25)
    return round(hip_abd, 4), round(thigh, 4), round(calf, 4)


class UnitreeQuadrupedUDPDriver:
    """Real-time Unitree Go2 / B2 SDK2 CycloneDDS-to-UDP bridge driver + binary LowCmd CRC-32."""

    def __init__(
        self,
        driver_name: str = "unitree_go2_dds_udp",
        host: str = "127.0.0.1",
        port: int = 9215,
        safety: Optional[QuadrupedSafetyConfig] = None,
    ) -> None:
        self.driver_name = driver_name
        self.host = host
        self.port = int(port)
        self.safety = safety or QuadrupedSafetyConfig()
        self.connected = False
        self.last_error = ""
        self.last_rtt_ms = 0.0
        self.commands_sent = 0
        self.last_telemetry: Dict[str, Any] = {}
        self._sock: Optional[socket.socket] = None

    @staticmethod
    def build_unitree_lowcmd_frame(joints_12rad: List[float], kp: float = 28.0, kd: float = 0.65) -> bytes:
        """Build Unitree SDK2-compatible binary LowCmd frame (header 0xFEEF + 12 motor cmds + CRC32)."""
        # Header (2B) + mode/flag (2B) + 12 motors x (mode 1B, q 4B, dq 4B, kp 4B, kd 4B, tau 4B = 21B) + CRC32 (4B)
        buf = bytearray(struct.pack("<HBB", 0xFEEF, 0x01, 0x00))
        for q in (joints_12rad[:12] + [0.0] * 12)[:12]:
            buf.extend(struct.pack("<Bfffff", 0x01, float(q), 0.0, float(kp), float(kd), 0.0))
        crc = zlib.crc32(buf) & 0xFFFFFFFF
        buf.extend(struct.pack("<I", crc))
        return bytes(buf)

    def connect(self) -> Dict[str, Any]:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.settimeout(0.6)
            t0 = time.perf_counter()
            self._sock.sendto(
                json.dumps({"type": "hello", "client": "Kinesis", "profile": self.driver_name}).encode("utf-8"),
                (self.host, self.port),
            )
            data, _ = self._sock.recvfrom(4096)
            self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
            resp = json.loads(data.decode("utf-8"))
            self.connected = True
            self.last_error = ""
            self.last_telemetry = resp
            return {"ok": True, "status": self.status(), "handshake": resp}
        except Exception as exc:
            self.connected = False
            self.last_error = (
                f"{self.driver_name} UDP {self.host}:{self.port} unreachable ({exc}). "
                "Run: python3 tools/hil_unitree_bridge.py"
            )
            return {"ok": False, "error": self.last_error}

    def send_command(self, state_cmd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.connected or self._sock is None:
            return None
        vel = state_cmd.get("vel", [0.0, 0.0, 0.0])
        safe_vel = [
            round(_clamp(vel[0], -self.safety.max_vx_mps, self.safety.max_vx_mps), 4),
            round(_clamp(vel[1], -self.safety.max_vy_mps, self.safety.max_vy_mps), 4),
            round(_clamp(vel[2], -self.safety.max_wz_rps, self.safety.max_wz_rps), 4),
        ]
        payload = {
            "type": "unitree_control",
            "profile": self.driver_name,
            "ts": round(time.time(), 4),
            "vel_cmd": safe_vel,
            "joints_12": state_cmd.get("joints_12", [0.0] * 12),
            "gait_mode": state_cmd.get("gait_mode", "idle"),
            "sport_action": state_cmd.get("active_behavior", "idle"),
            "body_height": state_cmd.get("body_height", 0.31),
        }
        try:
            t0 = time.perf_counter()
            self._sock.settimeout(0.02)
            self._sock.sendto(json.dumps(payload).encode("utf-8"), (self.host, self.port))
            self.commands_sent += 1
            data, _ = self._sock.recvfrom(4096)
            self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
            self.last_telemetry = json.loads(data.decode("utf-8"))
            return self.last_telemetry
        except socket.timeout:
            return self.last_telemetry
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def send_estop(self) -> Dict[str, Any]:
        if self._sock is not None:
            try:
                self._sock.sendto(
                    json.dumps({"type": "estop", "profile": self.driver_name}).encode("utf-8"),
                    (self.host, self.port),
                )
            except Exception:
                pass
        return {"ok": True, "estop_sent": True}

    def disconnect(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        self.connected = False

    def status(self) -> Dict[str, Any]:
        return {
            "driver": self.driver_name,
            "connected": self.connected,
            "endpoint": f"udp://{self.host}:{self.port}",
            "last_rtt_ms": round(self.last_rtt_ms, 2),
            "commands_sent": self.commands_sent,
            "last_error": self.last_error,
            "telemetry": self.last_telemetry,
        }


class UnitreeQuadrupedManager:
    """Simulated + Physical 12-DOF Unitree Go2 / B2 Quadruped Engine with Terrain Adaptation."""

    STAND_HEIGHT = 0.315  # Meters from foot bottom to hip center

    def __init__(self, terrain: TerrainEnvironmentManager) -> None:
        self.terrain = terrain
        self.active_mode: str = "unitree_go2_sim"
        self.driver: Optional[UnitreeQuadrupedUDPDriver] = None
        self.safety = QuadrupedSafetyConfig()
        self.visible: bool = True
        self.chassis_scale: float = 1.0  # 1.0 for Go2, 1.32 for B2

        sp = self.terrain.spec
        self.pos: List[float] = list(sp.quad_home_pos)
        self.yaw: float = sp.quad_home_yaw
        self.body_height: float = self.STAND_HEIGHT
        self.body_roll: float = 0.0
        self.body_pitch: float = 0.0
        self.ground_z: float = sp.floor_z

        self.cmd_vel: List[float] = [0.0, 0.0, 0.0]
        self.vel: List[float] = [0.0, 0.0, 0.0]
        self.gait_phase: float = 0.0
        self.gait_mode: str = "idle"  # idle | trot | walk | sit | down | hello | stretch | jump | patrol | climb_stairs | estop
        self.active_behavior: str = "idle"
        self._behavior_timer: float = 0.0
        self._behavior_phase: float = 0.0
        self._waypoints: List[Tuple[float, float]] = []
        self._wp_idx: int = 0
        self._posture_mode: str = "stand"  # stand | sit | down

        # 12 joints (FL, FR, RL, RR x [hip, thigh, calf])
        self.joints_12: List[float] = [0.0, 0.82, -1.62] * 4
        self.foot_contacts: Dict[str, bool] = {"FL": True, "FR": True, "RL": True, "RR": True}
        self.imu: Dict[str, float] = {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": round(math.degrees(self.yaw), 1), "gyro_z": 0.0}
        self.lidar_front_m: float = 1.42
        self.lidar_min_m: float = 0.78
        self.battery_pct: float = 93.8
        self.voltage_v: float = 28.9
        self.motor_temp_c: float = 34.5
        self.estop_active: bool = False
        self.last_status_note: str = "宇树 Unitree Go2 12-DOF 待命中（支持爬台阶/斜坡/崎岖碎石/巡检与 DDS-UDP 真机）"

    def on_environment_changed(self) -> None:
        """Reposition Unitree Go2 cleanly to the active terrain's safe spawn location."""
        sp = self.terrain.spec
        self.pos = [sp.quad_home_pos[0], sp.quad_home_pos[1], self.terrain.height_at(sp.quad_home_pos[0], sp.quad_home_pos[1], "quadruped")]
        self.yaw = sp.quad_home_yaw
        self.ground_z = self.pos[2]
        self.cmd_vel = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.active_behavior = "idle"
        self._waypoints = []
        self._posture_mode = "stand"
        self.gait_mode = "idle"
        self.body_height = self.STAND_HEIGHT
        self.last_status_note = f"宇树 Go2 已就位于「{sp.name_zh}」"

    def reset(self) -> None:
        self.estop_active = False
        self.on_environment_changed()

    def scan_hardware(self) -> Dict[str, Any]:
        return {
            "supported_drivers": [
                {"id": "unitree_go2_sim", "name": "宇树 Unitree Go2 官方 12-DOF CAD（全地形仿真）"},
                {"id": "unitree_go2_dds_udp", "name": "宇树 Unitree Go2 SDK2 / CycloneDDS UDP 网桥 (:9215)"},
                {"id": "unitree_b2_udp", "name": "宇树 Unitree B2 工业重载机器狗 UDP 网桥 (:9215)"},
            ],
            "default_udp_endpoint": "127.0.0.1:9215",
        }

    def connect(self, driver_id: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        if self.driver is not None:
            self.driver.disconnect()
            self.driver = None

        if driver_id == "unitree_go2_sim":
            self.active_mode = "unitree_go2_sim"
            self.chassis_scale = 1.0
            self.last_status_note = "已切换至宇树 Unitree Go2 官方 12-DOF CAD 仿真模式"
            return {"ok": True, "mode": self.active_mode, "snapshot": self.snapshot()}

        if driver_id in ("unitree_go2_dds_udp", "unitree_b2_udp"):
            drv = UnitreeQuadrupedUDPDriver(
                driver_name=driver_id,
                host=str(params.get("host", "127.0.0.1")),
                port=int(params.get("port", 9215)),
                safety=self.safety,
            )
            res = drv.connect()
            if res.get("ok"):
                self.driver = drv
                self.active_mode = driver_id
                self.chassis_scale = 1.32 if driver_id == "unitree_b2_udp" else 1.0
                self.last_status_note = f"已连接宇树实机/HIL 网桥 {driver_id} ({drv.host}:{drv.port})"
            return {**res, "mode": self.active_mode, "snapshot": self.snapshot()}

        return {"ok": False, "error": f"Unsupported quadruped driver: {driver_id}"}

    def disconnect(self) -> None:
        if self.driver is not None:
            self.driver.disconnect()
            self.driver = None
        self.active_mode = "unitree_go2_sim"

    def emergency_stop(self) -> Dict[str, Any]:
        self.estop_active = True
        self.cmd_vel = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.active_behavior = "estop"
        self.gait_mode = "estop"
        self._waypoints = []
        self.last_status_note = "宇树机器狗同步硬件急停已锁止（12 关节阻尼制动）"
        if self.driver and self.driver.connected:
            self.driver.send_estop()
        return {"ok": True, "estop": True}

    def apply_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        if cmd.get("estop"):
            return self.emergency_stop()
        if self.estop_active and cmd.get("action") in ("resume", "stand_up", "stand", "reset"):
            self.estop_active = False

        if "visible" in cmd:
            self.visible = bool(cmd["visible"])

        action = str(cmd.get("action", "")).strip().lower()
        duration = float(cmd.get("duration", 3.0) or 3.0)

        if isinstance(cmd.get("vel"), list) and len(cmd["vel"]) >= 3:
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "velocity"
            self._behavior_timer = max(0.4, duration)
            self._waypoints = []
            self.cmd_vel = [
                _clamp(float(cmd["vel"][0]), -self.safety.max_vx_mps, self.safety.max_vx_mps),
                _clamp(float(cmd["vel"][1]), -self.safety.max_vy_mps, self.safety.max_vy_mps),
                _clamp(float(cmd["vel"][2]), -self.safety.max_wz_rps, self.safety.max_wz_rps),
            ]
            self.last_status_note = f"宇树 Go2 速度控制 vx={self.cmd_vel[0]:.2f} wz={self.cmd_vel[2]:.2f}"
            return {"ok": True, "note": self.last_status_note, "state": self.get_state()}

        if action in ("stop", "halt", "stand", "stand_up", "balance_stand", "idle"):
            self.estop_active = False
            self._posture_mode = "stand"
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.active_behavior = "idle"
            self._behavior_timer = 0.0
            self._waypoints = []
            self.gait_mode = "idle"
            self.last_status_note = "宇树 Go2 已平衡站立待命"
        elif action in ("stand_down", "lie_down", "down", "crouch"):
            self.estop_active = False
            self._posture_mode = "down"
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.active_behavior = "down"
            self._behavior_timer = 0.0
            self._waypoints = []
            self.gait_mode = "down"
            self.last_status_note = "宇树 Go2 已低重心趴下休整"
        elif action == "sit":
            self.estop_active = False
            self._posture_mode = "sit"
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.active_behavior = "sit"
            self._behavior_timer = 0.0
            self._waypoints = []
            self.gait_mode = "sit"
            self.last_status_note = "宇树 Go2 乖巧坐下待命"
        elif action in ("walk_forward", "walk", "trot"):
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "velocity"
            self._behavior_timer = max(1.5, duration)
            self._waypoints = []
            spd = 0.62 if action == "trot" else 0.38
            self.cmd_vel = [min(spd, self.safety.max_vx_mps), 0.0, 0.0]
            self.last_status_note = f"宇树 Go2 启动对角{'小跑' if action == 'trot' else '前进'}步态 ({spd:.2f} m/s)"
        elif action == "walk_backward":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "velocity"
            self._behavior_timer = max(1.2, duration)
            self._waypoints = []
            self.cmd_vel = [-0.30, 0.0, 0.0]
            self.last_status_note = "宇树 Go2 稳定后退中"
        elif action == "turn_left":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "velocity"
            self._behavior_timer = max(1.0, duration)
            self._waypoints = []
            self.cmd_vel = [0.05, 0.0, 1.10]
            self.last_status_note = "宇树 Go2 原地左转"
        elif action == "turn_right":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "velocity"
            self._behavior_timer = max(1.0, duration)
            self._waypoints = []
            self.cmd_vel = [0.05, 0.0, -1.10]
            self.last_status_note = "宇树 Go2 原地右转"
        elif action in ("hello", "greet", "wave"):
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "hello"
            self._behavior_timer = 3.2
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self._waypoints = []
            self.last_status_note = "宇树 Go2 抬起右前爪招手打招呼！"
        elif action == "stretch":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "stretch"
            self._behavior_timer = 3.0
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self._waypoints = []
            self.last_status_note = "宇树 Go2 正在伸懒腰热身！"
        elif action == "jump":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "jump"
            self._behavior_timer = 1.4
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self._waypoints = []
            self.last_status_note = "宇树 Go2 原地弹跳展示爆发力！"
        elif action == "wiggle":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "wiggle"
            self._behavior_timer = 3.2
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self._waypoints = []
            self.last_status_note = "宇树 Go2 开心扭腰互动中！"
        elif action == "climb_stairs":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "climb_stairs"
            self._behavior_timer = 18.0
            self._wp_idx = 0
            if self.terrain.active_env_id == "outdoor_stairs_ramp":
                self._waypoints = [
                    (0.15, 0.0),
                    (1.68, 0.0),
                    (1.68, -1.15),
                    (-0.42, -1.15),
                    (-0.42, 0.0),
                ]
                self.last_status_note = "宇树 Go2 启动台阶-平台-15°斜坡自主闭环爬坡！"
            else:
                self._waypoints = [(1.15, 0.45), (1.15, -0.55), (-0.45, -0.55), (-0.45, 0.25)]
                self.last_status_note = "宇树 Go2 启动全地形越障航点行走！"
        elif action == "patrol":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "patrol"
            self._behavior_timer = 22.0
            self._wp_idx = 0
            env = self.terrain.active_env_id
            if env in ("optical_lab", "home_kitchen"):
                self._waypoints = [(1.25, 0.95), (-1.25, 0.95), (-1.25, -0.85), (1.25, -0.85), (1.02, 0.14)]
            elif env == "warehouse_logistics":
                self._waypoints = [(1.65, 0.0), (1.65, 0.85), (-1.45, 0.85), (-1.45, -0.75), (-0.65, 0.0)]
            else:
                self._waypoints = [(1.25, 0.65), (1.25, -0.75), (-1.05, -0.75), (-1.05, 0.65), (-0.42, 0.0)]
            self.last_status_note = f"宇树 Go2 在「{self.terrain.spec.name_zh}」启动自主巡检！"
        elif action == "home":
            self.estop_active = False
            self._posture_mode = "stand"
            sp = self.terrain.spec
            self.active_behavior = "patrol"
            self._behavior_timer = 10.0
            self._wp_idx = 0
            self._waypoints = [(sp.quad_home_pos[0], sp.quad_home_pos[1])]
            self.last_status_note = "宇树 Go2 自主返回初始待命位"
        elif action == "spin":
            self.estop_active = False
            self._posture_mode = "stand"
            self.active_behavior = "velocity"
            self._behavior_timer = max(3.0, duration)
            self._waypoints = []
            self.cmd_vel = [0.02, 0.0, min(1.35, self.safety.max_wz_rps)]
            self.last_status_note = "宇树 Go2 原地旋转 360°"
        elif action == "walk_to" and isinstance(cmd.get("target_pos"), list) and len(cmd["target_pos"]) >= 2:
            self.estop_active = False
            self._posture_mode = "stand"
            gx = _clamp(float(cmd["target_pos"][0]), -1.9, 1.9)
            gy = _clamp(float(cmd["target_pos"][1]), -1.4, 1.4)
            self.active_behavior = "patrol"
            self._behavior_timer = max(12.0, duration)
            self._wp_idx = 0
            self._waypoints = [(gx, gy)]
            self.last_status_note = f"宇树 Go2 自主导航前往坐标 ({gx:.2f}, {gy:.2f})"
        elif action in ("follow_waypoints", "circle", "square", "triangle", "figure8", "zigzag"):
            from .motion_composer import generate_mobile_waypoints

            self.estop_active = False
            self._posture_mode = "stand"
            raw_wps = cmd.get("waypoints")
            if isinstance(raw_wps, list) and raw_wps:
                wps = [
                    (_clamp(float(p[0]), -1.9, 1.9), _clamp(float(p[1]), -1.4, 1.4))
                    for p in raw_wps[:24]
                    if isinstance(p, (list, tuple)) and len(p) >= 2
                ]
            else:
                rad = float(cmd.get("radius", 0.65) or 0.65)
                c = cmd.get("center")
                cx = float(c[0]) if isinstance(c, list) and len(c) >= 2 else self.pos[0] * 0.4
                cy = float(c[1]) if isinstance(c, list) and len(c) >= 2 else self.pos[1] * 0.4
                gen = generate_mobile_waypoints(action, (cx, cy), rad, (-1.8, 1.8), (-1.2, 1.2))
                wps = [(p[0], p[1]) for p in gen]
            if wps:
                self.active_behavior = "patrol"
                self._behavior_timer = max(20.0, len(wps) * 4.0)
                self._wp_idx = 0
                self._waypoints = wps
                self.last_status_note = f"宇树 Go2 启动自定义轨迹「{action}」（共 {len(wps)} 个地形航点）"

        return {"ok": True, "action": action, "note": self.last_status_note, "state": self.get_state()}

    def _compute_lidar_front(self) -> Tuple[float, float]:
        """Synthetic 4D LiDAR L1 forward range to arena edges & static obstacles/stairs."""
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        sp = self.terrain.spec
        best_front = 3.2
        for wx in sp.quad_bounds_x:
            if abs(fx) > 1e-4:
                t = (wx - self.pos[0]) / fx
                if 0.05 < t < best_front:
                    best_front = t
        for wy in sp.quad_bounds_y:
            if abs(fy) > 1e-4:
                t = (wy - self.pos[1]) / fy
                if 0.05 < t < best_front:
                    best_front = t
        min_d = best_front
        for ob in sp.obstacles_xy:
            dx = ob["x"] - self.pos[0]
            dy = ob["y"] - self.pos[1]
            dist = max(0.15, math.hypot(dx, dy) - max(ob["hx"], ob["hy"]))
            min_d = min(min_d, dist)
            if dist < best_front and (dx * fx + dy * fy) > 0.65 * max(0.01, math.hypot(dx, dy)):
                best_front = dist
        return round(best_front, 2), round(min_d, 2)

    def step(self, dt: float, arm_estop: bool = False) -> Dict[str, Any]:
        """Advance 12-DOF Unitree Go2 terrain-adaptive locomotion, analytical leg IK, and HIL sync."""
        if arm_estop and not self.estop_active:
            self.emergency_stop()
        elif not arm_estop and self.estop_active:
            self.estop_active = False
            self.active_behavior = "idle"
            self.gait_mode = "idle"

        if self.estop_active:
            return self.get_state()

        self._behavior_phase += dt
        if self._behavior_timer > 0.0:
            self._behavior_timer = max(0.0, self._behavior_timer - dt)
            if self._behavior_timer <= 0.0 and self.active_behavior not in ("idle", "sit", "down"):
                self.active_behavior = "idle"
                self.cmd_vel = [0.0, 0.0, 0.0]
                self._waypoints = []

        # Autonomous waypoint follower for patrol / climb_stairs / home
        if self._waypoints and self._wp_idx < len(self._waypoints):
            gx, gy = self._waypoints[self._wp_idx]
            dx, dy = gx - self.pos[0], gy - self.pos[1]
            dist = math.hypot(dx, dy)
            if dist < 0.14:
                self._wp_idx += 1
                if self._wp_idx >= len(self._waypoints):
                    self.cmd_vel = [0.0, 0.0, 0.0]
                    self.active_behavior = "idle"
                    self._waypoints = []
                    self._behavior_timer = 0.0
                    self.last_status_note = "宇树 Go2 已完成自主地形导航任务！"
            else:
                goal_yaw = math.atan2(dy, dx)
                yaw_err = _wrap_angle(goal_yaw - self.yaw)
                if abs(yaw_err) > 0.42:
                    self.cmd_vel = [0.06, 0.0, _clamp(yaw_err * 2.0, -1.25, 1.25)]
                else:
                    cruise = 0.44 if self.active_behavior == "climb_stairs" else 0.56
                    self.cmd_vel = [min(cruise, dist * 1.45), 0.0, _clamp(yaw_err * 1.9, -1.1, 1.1)]

        # Smooth velocity dynamics
        for i in range(3):
            self.vel[i] += (self.cmd_vel[i] - self.vel[i]) * min(1.0, dt * 7.5)

        speed_lin = math.hypot(self.vel[0], self.vel[1])
        speed_ang = abs(self.vel[2])

        # Integrate planar locomotion & enforce terrain obstacles/geofence
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.pos[0] + (self.vel[0] * c - self.vel[1] * s) * dt
        ny = self.pos[1] + (self.vel[0] * s + self.vel[1] * c) * dt
        nx, ny = self.terrain.resolve_obstacles(nx, ny, radius=0.30 * self.chassis_scale)
        self.pos[0], self.pos[1] = nx, ny
        self.yaw = _wrap_angle(self.yaw + self.vel[2] * dt)

        # Sample terrain elevation at all 4 hip/foot projections for authentic slope pitch/roll!
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        hip_local = [
            (GO2_HIP_X, GO2_HIP_Y + GO2_HIP_OFFSET_Y),    # FL
            (GO2_HIP_X, -(GO2_HIP_Y + GO2_HIP_OFFSET_Y)), # FR
            (-GO2_HIP_X, GO2_HIP_Y + GO2_HIP_OFFSET_Y),   # RL
            (-GO2_HIP_X, -(GO2_HIP_Y + GO2_HIP_OFFSET_Y)),# RR
        ]
        foot_gz = []
        for hx, hy in hip_local:
            wx = self.pos[0] + (hx * c - hy * s) * self.chassis_scale
            wy = self.pos[1] + (hx * s + hy * c) * self.chassis_scale
            foot_gz.append(self.terrain.height_at(wx, wy, channel="quadruped"))

        z_front = 0.5 * (foot_gz[0] + foot_gz[1])
        z_rear = 0.5 * (foot_gz[2] + foot_gz[3])
        z_left = 0.5 * (foot_gz[0] + foot_gz[2])
        z_right = 0.5 * (foot_gz[1] + foot_gz[3])
        mean_gz = 0.25 * sum(foot_gz)
        terrain_pitch = _clamp(-math.atan2(z_front - z_rear, 2.0 * GO2_HIP_X * self.chassis_scale), -0.45, 0.45)
        terrain_roll = _clamp(math.atan2(z_left - z_right, 2.0 * (GO2_HIP_Y + GO2_HIP_OFFSET_Y) * self.chassis_scale), -0.35, 0.35)
        max_relief = max(foot_gz) - min(foot_gz)

        # Target body height, roll/pitch, and per-foot targets in hip-local coords (dx, dy, dz)
        base_h = self.STAND_HEIGHT
        add_roll = 0.0
        add_pitch = 0.0
        jump_z_off = 0.0
        # Default stance foot offsets relative to hip joint: directly below hip + lateral offset
        foot_targets = [
            [0.0,  GO2_HIP_OFFSET_Y, -base_h + GO2_FOOT_RADIUS],  # FL
            [0.0, -GO2_HIP_OFFSET_Y, -base_h + GO2_FOOT_RADIUS],  # FR
            [0.0,  GO2_HIP_OFFSET_Y, -base_h + GO2_FOOT_RADIUS],  # RL
            [0.0, -GO2_HIP_OFFSET_Y, -base_h + GO2_FOOT_RADIUS],  # RR
        ]
        contacts = [True, True, True, True]

        if speed_lin > 0.02 or speed_ang > 0.06:
            # Diagonal-pair trot gait (FL+RR vs FR+RL) with automatic step-height boost on stairs/rocks!
            self.gait_mode = "trot" if speed_lin > 0.35 else "walk"
            freq = 2.4 + 2.2 * speed_lin + 0.45 * speed_ang
            self.gait_phase = (self.gait_phase + dt * freq * 2.0 * math.pi) % (2.0 * math.pi)
            step_h = _clamp(0.062 + 0.72 * max_relief, 0.055, self.safety.max_step_height_m)
            stride_x = _clamp(self.vel[0] * 0.17, -0.11, 0.11)
            stride_y = _clamp(self.vel[1] * 0.14, -0.06, 0.06)
            turn_y = _clamp(self.vel[2] * 0.06, -0.065, 0.065)

            # Phases: FL=0, FR=pi, RL=pi, RR=0 (classic Unitree trot!)
            phases = (0.0, math.pi, math.pi, 0.0)
            for idx, ph0 in enumerate(phases):
                ph = self.gait_phase + ph0
                swing = math.sin(ph)
                lift = max(0.0, math.sin(ph))
                is_front = idx < 2
                is_left = idx in (0, 2)
                # Individual foot height adaptation to local terrain relief!
                local_z_delta = _clamp(foot_gz[idx] - mean_gz, -0.10, 0.10)
                fx = stride_x * math.cos(ph)
                fy = (GO2_HIP_OFFSET_Y if is_left else -GO2_HIP_OFFSET_Y) + stride_y * math.cos(ph) + (turn_y if is_front else -turn_y) * math.cos(ph)
                fz = -base_h + GO2_FOOT_RADIUS + local_z_delta + step_h * (lift ** 0.85)
                foot_targets[idx] = [fx, fy, fz]
                contacts[idx] = lift < 0.18
            base_h = self.STAND_HEIGHT + 0.012 * abs(math.cos(self.gait_phase))
            add_roll = 0.035 * math.sin(self.gait_phase)
            add_pitch = 0.03 * (self.vel[0] / max(self.safety.max_vx_mps, 0.1))
        elif self.active_behavior == "hello":
            self.gait_mode = "hello"
            p = self._behavior_phase * 7.5
            base_h = 0.305
            add_pitch = -0.14
            add_roll = -0.08
            # Raise FR paw high and wave!
            foot_targets[1] = [0.22, -GO2_HIP_OFFSET_Y - 0.04 + 0.06 * math.sin(p), -0.04 + 0.05 * math.cos(p)]
            contacts = [True, False, True, True]
        elif self.active_behavior == "stretch":
            self.gait_mode = "stretch"
            s_env = math.sin(min(math.pi, self._behavior_phase * (math.pi / 3.0)))
            base_h = self.STAND_HEIGHT - 0.075 * s_env
            add_pitch = 0.32 * s_env
            foot_targets[0][0] = 0.10 * s_env
            foot_targets[1][0] = 0.10 * s_env
            foot_targets[2][0] = -0.08 * s_env
            foot_targets[3][0] = -0.08 * s_env
        elif self.active_behavior == "jump":
            self.gait_mode = "jump"
            t = self._behavior_phase
            if t < 0.35:
                # Crouch load
                u = t / 0.35
                base_h = self.STAND_HEIGHT - 0.11 * u
            elif t < 0.95:
                # Airborne parabola!
                u = (t - 0.35) / 0.60
                jump_z_off = 0.24 * math.sin(u * math.pi)
                base_h = self.STAND_HEIGHT + 0.03 * math.sin(u * math.pi)
                contacts = [False, False, False, False]
            else:
                # Soft landing cushion
                u = (t - 0.95) / 0.45
                base_h = self.STAND_HEIGHT - 0.05 * math.sin(min(1.0, u) * math.pi)
            for idx in range(4):
                foot_targets[idx][2] = -base_h + GO2_FOOT_RADIUS
        elif self.active_behavior == "wiggle":
            self.gait_mode = "wiggle"
            p = self._behavior_phase * 8.5
            add_roll = 0.16 * math.sin(p)
            add_pitch = 0.06 * math.cos(p * 0.5)
            base_h = self.STAND_HEIGHT - 0.025 + 0.018 * abs(math.sin(p))
            for idx in range(4):
                foot_targets[idx][2] = -base_h + GO2_FOOT_RADIUS
        elif self._posture_mode == "sit":
            self.gait_mode = "sit"
            base_h = 0.255
            add_pitch = -0.26
            foot_targets[0] = [0.05,  GO2_HIP_OFFSET_Y, -0.31]
            foot_targets[1] = [0.05, -GO2_HIP_OFFSET_Y, -0.31]
            foot_targets[2] = [0.05,  GO2_HIP_OFFSET_Y, -0.185]
            foot_targets[3] = [0.05, -GO2_HIP_OFFSET_Y, -0.185]
        elif self._posture_mode == "down":
            self.gait_mode = "down"
            base_h = 0.145
            for idx in range(4):
                is_left = idx in (0, 2)
                foot_targets[idx] = [0.03 if idx < 2 else -0.02, GO2_HIP_OFFSET_Y if is_left else -GO2_HIP_OFFSET_Y, -0.125]
        else:
            self.gait_mode = "idle"
            breath = math.sin(self._behavior_phase * 2.0)
            base_h = self.STAND_HEIGHT + 0.004 * breath
            for idx in range(4):
                local_z_delta = _clamp(foot_gz[idx] - mean_gz, -0.08, 0.08)
                foot_targets[idx][2] = -base_h + GO2_FOOT_RADIUS + local_z_delta

        # Solve 12-DOF analytical IK for all 4 legs
        q_target: List[float] = []
        for idx in range(4):
            is_left = idx in (0, 2)
            dx, dy, dz = foot_targets[idx]
            h_j, t_j, c_j = solve_go2_leg_ik(dx, dy, dz, is_left=is_left)
            q_target.extend([h_j, t_j, c_j])

        # Smooth chassis height, orientation & joint tracking
        alpha = min(1.0, dt * 14.0)
        self.ground_z += (mean_gz - self.ground_z) * min(1.0, dt * 12.0)
        self.pos[2] = self.ground_z + jump_z_off
        self.body_height += (base_h - self.body_height) * alpha
        self.body_roll += ((terrain_roll + add_roll) - self.body_roll) * alpha
        self.body_pitch += ((terrain_pitch + add_pitch) - self.body_pitch) * alpha
        for i in range(12):
            self.joints_12[i] += (q_target[i] - self.joints_12[i]) * min(1.0, dt * 18.0)

        self.foot_contacts = {GO2_LEG_NAMES[i]: contacts[i] for i in range(4)}
        self.lidar_front_m, self.lidar_min_m = self._compute_lidar_front()
        self.imu = {
            "roll_deg": round(math.degrees(self.body_roll), 2),
            "pitch_deg": round(math.degrees(self.body_pitch), 2),
            "yaw_deg": round(math.degrees(self.yaw), 1),
            "gyro_z": round(self.vel[2], 3),
        }
        drain = (0.008 if speed_lin > 0.02 else 0.001) * dt
        self.battery_pct = max(10.0, self.battery_pct - drain)
        self.voltage_v = round(25.2 + 4.0 * (self.battery_pct / 100.0), 2)
        self.motor_temp_c = round(34.0 + 4.5 * min(1.0, speed_lin) + 0.4 * math.sin(self._behavior_phase * 0.4), 1)

        # Sync with real Unitree Go2 / B2 UDP bridge if connected
        if self.driver is not None and self.driver.connected:
            tel = self.driver.send_command(self.get_state())
            if isinstance(tel, dict):
                if isinstance(tel.get("imu"), dict):
                    self.imu.update(tel["imu"])
                if "battery_pct" in tel:
                    self.battery_pct = float(tel["battery_pct"])
                if "lidar_front_m" in tel:
                    self.lidar_front_m = float(tel["lidar_front_m"])

        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "visible": self.visible,
            "driver": self.active_mode,
            "model": "Unitree B2 (12-DOF Industrial)" if "b2" in self.active_mode else "Unitree Go2 (12-DOF Official CAD)",
            "chassis_scale": self.chassis_scale,
            "connected": self.driver.connected if self.driver else True,
            "pos": [round(v, 4) for v in self.pos],
            "ground_z": round(self.ground_z, 4),
            "yaw": round(self.yaw, 4),
            "body_height": round(self.body_height, 4),
            "body_roll": round(self.body_roll, 4),
            "body_pitch": round(self.body_pitch, 4),
            "vel": [round(v, 4) for v in self.vel],
            "gait_mode": self.gait_mode,
            "active_behavior": self.active_behavior,
            "joints_12": [round(v, 4) for v in self.joints_12],
            "foot_contacts": dict(self.foot_contacts),
            "imu": dict(self.imu),
            "lidar_front_m": self.lidar_front_m,
            "lidar_min_m": self.lidar_min_m,
            "battery_pct": round(self.battery_pct, 1),
            "voltage_v": self.voltage_v,
            "motor_temp_c": self.motor_temp_c,
            "estop": self.estop_active,
            "status_note": self.last_status_note,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active_mode": self.active_mode,
            "connected": self.driver.connected if self.driver else True,
            "visible": self.visible,
            "safety_max_vx_mps": self.safety.max_vx_mps,
            "driver": self.driver.status() if self.driver else {"driver": "unitree_go2_sim", "connected": True},
            "state": self.get_state(),
        }
