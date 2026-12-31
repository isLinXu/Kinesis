"""Desktop & Companion Robot Subsystem (NVIDIA Isaac Lab / Open Duck Mini · Microduck & More).

Implements a unified Device Abstraction Layer (DAL) for desktop companion & bipedal robots
operating alongside the 7-DOF Franka Emika Panda on the Kinesis workbench:
  1. `microduck_sim`        : Built-in 15-DOF NVIDIA / Open Duck Mini · Microduck (小黄鸭)
                              (10-DOF bipedal legs + 4-DOF neck/head + articulated beak + 2 antennas
                              + BNO055 9-DOF IMU + foot contacts + 8x8 ToF LiDAR + emotion LED)
  2. `microduck_udp`        : Real-time 50Hz UDP/JSON bridge for Microduck Python SDK /
                              Open_Duck_Mini_Runtime ONNX RL policy (RK3566 / Raspberry Pi)
  3. `microduck_sts_serial` : Direct Feetech STS3215 14-servo USB-TTL serial bus driver (1 Mbps)
  4. `reachy_mini_udp`      : Pollen Robotics / Hugging Face Reachy Mini 6-DOF head + antennas UDP
  5. `desktop_pet_udp`      : Generic desktop companion / quadruped (Mini Pupper / DeskPet) UDP
"""

from __future__ import annotations

import glob
import json
import math
import socket
import struct
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

try:
    import serial  # type: ignore
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


LEG_JOINT_NAMES = [
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle",
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle",
]
HEAD_JOINT_NAMES = ["neck_pitch", "head_pitch", "head_yaw", "head_roll"]

EMOTION_COLORS: Dict[str, str] = {
    "neutral": "#38bdf8",
    "happy": "#10b981",
    "curious": "#f59e0b",
    "excited": "#a855f7",
    "alert": "#ef4444",
    "sleepy": "#64748b",
}


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


@dataclass
class DesktopRobotSafetyConfig:
    max_vx_mps: float = 0.22
    max_vy_mps: float = 0.14
    max_wz_rps: float = 1.60
    x_bounds: tuple = (-0.45, 0.45)
    y_bounds: tuple = (-0.24, 0.24)
    min_arm_base_clearance: float = 0.20


class PhysicalDesktopRobotDriver:
    """Base interface for physical desktop/bipedal robots mirrored by Kinesis."""

    driver_name: str = "base"

    def __init__(self, safety: Optional[DesktopRobotSafetyConfig] = None) -> None:
        self.safety = safety or DesktopRobotSafetyConfig()
        self.connected: bool = False
        self.last_error: str = ""
        self.last_rtt_ms: float = 0.0
        self.commands_sent: int = 0
        self.last_telemetry: Dict[str, Any] = {}

    def connect(self) -> Dict[str, Any]:
        raise NotImplementedError

    def send_command(self, state_cmd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def send_estop(self) -> Dict[str, Any]:
        raise NotImplementedError

    def disconnect(self) -> None:
        self.connected = False

    def status(self) -> Dict[str, Any]:
        return {
            "driver": self.driver_name,
            "connected": self.connected,
            "last_error": self.last_error,
            "last_rtt_ms": round(self.last_rtt_ms, 2),
            "commands_sent": self.commands_sent,
            "max_vx_mps": self.safety.max_vx_mps,
            "telemetry": self.last_telemetry,
        }


class MicroduckUDPBridgeDriver(PhysicalDesktopRobotDriver):
    """Real-time UDP/JSON bridge to Microduck / Open Duck Mini ONNX runtime or Reachy Mini / DeskPet."""

    driver_name = "microduck_udp"

    def __init__(
        self,
        driver_id: str = "microduck_udp",
        host: str = "127.0.0.1",
        port: int = 9200,
        safety: Optional[DesktopRobotSafetyConfig] = None,
    ) -> None:
        super().__init__(safety)
        self.driver_name = driver_id
        self.host = host
        self.port = int(port)
        self._sock: Optional[socket.socket] = None

    def connect(self) -> Dict[str, Any]:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.settimeout(0.25)
            t0 = time.perf_counter()
            self._sock.sendto(
                json.dumps({"type": "ping", "profile": self.driver_name, "ts": time.time()}).encode("utf-8"),
                (self.host, self.port),
            )
            data, _ = self._sock.recvfrom(4096)
            resp = json.loads(data.decode("utf-8"))
            self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
            self.connected = True
            self.last_error = ""
            self.last_telemetry = resp
            return {"ok": True, "status": self.status(), "handshake": resp}
        except Exception as exc:
            self.connected = False
            self.last_error = (
                f"{self.driver_name} UDP {self.host}:{self.port} unreachable ({exc}). "
                "Run: python3 tools/hil_microduck_bridge.py"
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
            "type": "desktop_control",
            "profile": self.driver_name,
            "ts": round(time.time(), 4),
            "vel_cmd": safe_vel,
            "leg_joints": state_cmd.get("leg_joints", [0.0] * 10),
            "head_joints": state_cmd.get("head_joints", [0.0] * 4),
            "antennas": state_cmd.get("antennas", [0.0, 0.0]),
            "beak": state_cmd.get("beak", 0.0),
            "emotion": state_cmd.get("emotion", "neutral"),
            "gait_state": state_cmd.get("gait_state", "idle"),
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
        super().disconnect()


class MicroduckFeetechSerialDriver(PhysicalDesktopRobotDriver):
    """Direct Feetech STS3215 14-servo USB-TTL serial driver for Open Duck Mini / Microduck.

    Servo ID map (Open Duck Mini v2 standard):
      - IDs 1..5  : Left leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
      - IDs 6..10 : Right leg (hip_yaw, hip_roll, hip_pitch, knee, ankle)
      - IDs 11..14: Neck/Head (neck_pitch, head_pitch, head_yaw, head_roll)
    """

    driver_name = "microduck_sts_serial"

    def __init__(
        self,
        port: str = "/dev/cu.usbmodem0002",
        baudrate: int = 1000000,
        safety: Optional[DesktopRobotSafetyConfig] = None,
    ) -> None:
        super().__init__(safety)
        self.port = port
        self.baudrate = int(baudrate)
        self._ser = None

    @staticmethod
    def build_sts_sync_write_14(joints_14rad: List[float], speed_tick: int = 420) -> bytes:
        """Build genuine Feetech STS3215 Sync-Write (0x83) packet for 14 servos (reg 0x2A, len 6)."""
        params = bytearray([0x2A, 6])
        for sid, rad in enumerate(joints_14rad[:14], start=1):
            tick = max(350, min(3745, int(round(2048 + rad * (2048.0 / math.pi)))))
            params.extend(struct.pack("<BHHH", sid, tick, 0, speed_tick))
        length = len(params) + 2
        body = bytes([0xFE, length, 0x83]) + bytes(params)
        checksum = (~sum(body)) & 0xFF
        return b"\xFF\xFF" + body + bytes([checksum])

    @staticmethod
    def build_sts_torque_broadcast(enable: bool) -> bytes:
        body = bytes([0xFE, 4, 0x03, 0x28, 1 if enable else 0])
        checksum = (~sum(body)) & 0xFF
        return b"\xFF\xFF" + body + bytes([checksum])

    def connect(self) -> Dict[str, Any]:
        if not HAS_SERIAL:
            self.last_error = "pyserial not installed (run: pip install pyserial)"
            return {"ok": False, "error": self.last_error}
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=0.05)
            self._ser.write(self.build_sts_torque_broadcast(True))
            self.connected = True
            self.last_error = ""
            return {"ok": True, "status": self.status()}
        except Exception as exc:
            self.connected = False
            self.last_error = f"Microduck STS3215 serial failed on {self.port}: {exc}"
            return {"ok": False, "error": self.last_error}

    def send_command(self, state_cmd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.connected or self._ser is None:
            return None
        q14 = list(state_cmd.get("leg_joints", [0.0] * 10))[:10] + list(state_cmd.get("head_joints", [0.0] * 4))[:4]
        try:
            self._ser.write(self.build_sts_sync_write_14(q14))
            self.commands_sent += 1
            self.last_telemetry = {"port": self.port, "servos_active": 14}
            return self.last_telemetry
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def send_estop(self) -> Dict[str, Any]:
        if self._ser is not None:
            try:
                self._ser.write(self.build_sts_torque_broadcast(False))
            except Exception:
                pass
        return {"ok": True, "estop_sent": True}

    def disconnect(self) -> None:
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        super().disconnect()


class DesktopRobotManager:
    """Simulated + Physical Desktop Robot Engine featuring NVIDIA Microduck (小黄鸭)."""

    HOME_POS = [-0.36, 0.14, 0.0]
    HOME_YAW = -0.35
    JOINT_NAMES = LEG_JOINT_NAMES + HEAD_JOINT_NAMES + ["beak", "antenna_left", "antenna_right"]
    JOINT_LIMITS = [(-1.4, 1.4)] * 14 + [(0.0, 1.0), (-0.8, 0.9), (-0.8, 0.9)]

    def __init__(self) -> None:
        self.active_mode: str = "microduck_sim"
        self.driver: Optional[PhysicalDesktopRobotDriver] = None
        self.safety = DesktopRobotSafetyConfig()
        self.visible: bool = True
        self._terrain: Any = None
        self._active_home_pos: List[float] = list(self.HOME_POS)
        self._active_home_yaw: float = self.HOME_YAW

        # Pose on Kinesis desktop (meters, radians)
        self.pos: List[float] = list(self.HOME_POS)
        self.yaw: float = self.HOME_YAW
        self.body_height: float = 0.125
        self.body_roll: float = 0.0
        self.body_pitch: float = 0.0

        # Commanded & actual velocities [vx, vy, wz]
        self.cmd_vel: List[float] = [0.0, 0.0, 0.0]
        self.vel: List[float] = [0.0, 0.0, 0.0]
        self.gait_phase: float = 0.0
        self.gait_state: str = "idle"  # idle | walking | turning | dancing | crouching | greeting | estop

        # 10 leg joints + 4 head/neck joints + 2 expressive antennas + articulated beak
        self.leg_joints: List[float] = [0.0] * 10
        self.head_joints: List[float] = [0.0, 0.0, 0.0, 0.0]  # neck_pitch, head_pitch, head_yaw, head_roll
        self.head_targets: List[float] = [0.0, 0.0, 0.0, 0.0]
        self.antennas: List[float] = [0.25, 0.25]  # left, right (-0.6..+0.9 rad)
        self.beak: float = 0.0  # 0=closed, 1=open (quack/grasp)

        # Behavior & emotions
        self.colorway: str = "classic"  # classic (Cream) | charcoal (Graphite) | purple (Lavender) | blue (Sky)
        self.emotion: str = "neutral"
        self.active_behavior: str = "idle"
        self._behavior_timer: float = 0.0
        self._behavior_phase: float = 0.0
        self.look_at_target: Optional[str] = None
        self.look_at_pos: Optional[List[float]] = None
        self._nav_goal: Optional[List[float]] = None
        self._nav_waypoints: List[List[float]] = []

        # Optional model-driven low-level control.  These vectors are used by
        # the simulation only and are exposed through the unified embodied API.
        self._joint_control_mode: str = "behavior"
        self._joint_target: List[float] = [0.0] * len(self.JOINT_NAMES)
        self._joint_velocity: List[float] = [0.0] * len(self.JOINT_NAMES)
        self._joint_torque: List[float] = [0.0] * len(self.JOINT_NAMES)

        # Onboard sensors (BNO055 IMU, foot switches, 8x8 ToF LiDAR, NP-F550 battery)
        self.imu: Dict[str, float] = {"roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": round(math.degrees(self.yaw), 1), "gyro_z": 0.0}
        self.foot_contacts: Dict[str, bool] = {"left": True, "right": True}
        self.tof_front_m: float = 0.42
        self.battery_pct: float = 96.4
        self.voltage_v: float = 8.12
        self.policy_mode: str = "isaac_lab_microduck_onnx_v2"
        self.estop_active: bool = False
        self.last_status_note: str = "Microduck 小黄鸭桌面待命（15-DOF · Isaac Lab ONNX 步态）"

    def on_environment_changed(self, terrain: Any) -> None:
        """Adapt Microduck's home pose, geofence bounds, and elevation to the active terrain."""
        self._terrain = terrain
        sp = terrain.spec
        self._active_home_pos = list(sp.duck_home_pos)
        self._active_home_yaw = sp.duck_home_yaw
        self.safety.x_bounds = sp.duck_bounds_x
        self.safety.y_bounds = sp.duck_bounds_y
        gz = terrain.height_at(sp.duck_home_pos[0], sp.duck_home_pos[1], channel="desktop_robot")
        self.pos = [sp.duck_home_pos[0], sp.duck_home_pos[1], gz]
        self.yaw = sp.duck_home_yaw
        self.cmd_vel = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.active_behavior = "idle"
        self._nav_goal = None
        self._nav_waypoints = []

    def reset(self) -> None:
        self.pos = list(self._active_home_pos)
        if self._terrain is not None:
            self.pos[2] = self._terrain.height_at(self.pos[0], self.pos[1], channel="desktop_robot")
        self.yaw = self._active_home_yaw
        self.body_height = 0.125
        self.body_roll = 0.0
        self.body_pitch = 0.0
        self.cmd_vel = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.gait_phase = 0.0
        self.gait_state = "idle"
        self.leg_joints = [0.0] * 10
        self.head_joints = [0.0, 0.0, 0.0, 0.0]
        self.head_targets = [0.0, 0.0, 0.0, 0.0]
        self.antennas = [0.25, 0.25]
        self.beak = 0.0
        self.emotion = "neutral"
        self.active_behavior = "idle"
        self._behavior_timer = 0.0
        self._behavior_phase = 0.0
        self.look_at_target = None
        self.look_at_pos = None
        self._nav_goal = None
        self._nav_waypoints = []
        self._joint_control_mode = "behavior"
        self._joint_target = [0.0] * len(self.JOINT_NAMES)
        self._joint_velocity = [0.0] * len(self.JOINT_NAMES)
        self._joint_torque = [0.0] * len(self.JOINT_NAMES)
        self.estop_active = False
        self.last_status_note = "Microduck 小黄鸭已复位至桌面左侧待命位"

    def scan_hardware(self) -> Dict[str, Any]:
        serial_ports = sorted(glob.glob("/dev/cu.usb*") + glob.glob("/dev/tty.usb*") + glob.glob("/dev/ttyACM*"))
        return {
            "serial_ports": serial_ports,
            "pyserial_available": HAS_SERIAL,
            "supported_drivers": [
                {"id": "microduck_sim", "name": "英伟达 Microduck / Open Duck Mini 小黄鸭（内置 15-DOF 3D 仿真）"},
                {"id": "microduck_udp", "name": "英伟达 Microduck 小黄鸭 UDP 网桥（Isaac Lab ONNX / RK3566 / Pi）"},
                {"id": "microduck_sts_serial", "name": "Open Duck Mini v2 Feetech STS3215 14舵机 USB-TTL 串口直驱"},
                {"id": "reachy_mini_udp", "name": "Pollen / Hugging Face Reachy Mini 桌面伴随机器人 UDP 网桥"},
                {"id": "desktop_pet_udp", "name": "通用桌面机器人（Mini Pupper / DeskPet）统一 UDP/JSON 网桥"},
            ],
            "actions": [
                "walk_forward", "walk_backward", "turn_left", "turn_right",
                "greet", "dance", "nod", "shake_head", "quack", "crouch",
                "curious", "look_at", "home", "stop",
            ],
            "emotions": list(EMOTION_COLORS.keys()),
        }

    def connect(self, driver_id: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        self.disconnect()
        if "max_vx_mps" in params:
            self.safety.max_vx_mps = _clamp(float(params["max_vx_mps"]), 0.05, 0.35)

        if driver_id == "microduck_sim":
            self.active_mode = "microduck_sim"
            self.visible = True
            self.last_status_note = "已切换至内置 Microduck 小黄鸭 15-DOF 3D 仿真"
            return {"ok": True, "mode": self.active_mode}

        if driver_id in ("microduck_udp", "reachy_mini_udp", "desktop_pet_udp"):
            default_port = 9210 if driver_id == "reachy_mini_udp" else 9200
            drv: PhysicalDesktopRobotDriver = MicroduckUDPBridgeDriver(
                driver_id=driver_id,
                host=str(params.get("host", "127.0.0.1")),
                port=int(params.get("port", default_port)),
                safety=self.safety,
            )
        elif driver_id == "microduck_sts_serial":
            drv = MicroduckFeetechSerialDriver(
                port=str(params.get("port", "/dev/cu.usbmodem0002")),
                baudrate=int(params.get("baudrate", 1000000)),
                safety=self.safety,
            )
        else:
            return {"ok": False, "error": f"Unknown desktop robot driver: {driver_id}"}

        res = drv.connect()
        if res.get("ok"):
            self.driver = drv
            self.active_mode = driver_id
            self.visible = True
            self.last_status_note = f"已连接桌面机器人驱动：{driver_id}"
            return {"ok": True, "mode": self.active_mode, "driver": drv.status()}
        self.active_mode = "microduck_sim"
        return {"ok": False, "mode": self.active_mode, "error": res.get("error", "Connection failed")}

    def disconnect(self) -> None:
        if self.driver is not None:
            self.driver.disconnect()
            self.driver = None
        self.active_mode = "microduck_sim"

    def emergency_stop(self) -> None:
        self.estop_active = True
        self.cmd_vel = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.active_behavior = "estop"
        self._behavior_timer = 0.0
        self._nav_goal = None
        self.gait_state = "estop"
        self.emotion = "alert"
        self.last_status_note = "桌面机器人安全急停已锁定"
        if self.driver is not None and self.driver.connected:
            self.driver.send_estop()

    def _get_joint_vector(self) -> List[float]:
        return list(self.leg_joints) + list(self.head_joints) + [self.beak] + list(self.antennas)

    def _set_joint_vector(self, values: List[float]) -> None:
        self.leg_joints = list(values[:10])
        self.head_joints = list(values[10:14])
        self.beak = _clamp(values[14], 0.0, 1.0)
        self.antennas = [_clamp(values[15], -0.8, 0.9), _clamp(values[16], -0.8, 0.9)]

    def _step_raw_joint_control(self, dt: float) -> None:
        q = self._get_joint_vector()
        if self._joint_control_mode == "joint_position":
            q = [cur + _clamp(target - cur, -2.5 * dt, 2.5 * dt)
                 for cur, target in zip(q, self._joint_target)]
        elif self._joint_control_mode == "joint_velocity":
            q = [cur + _clamp(v * dt, -2.5 * dt, 2.5 * dt)
                 for cur, v in zip(q, self._joint_velocity)]
        elif self._joint_control_mode == "torque":
            q = [cur + _clamp(t * dt * dt, -1.5 * dt, 1.5 * dt)
                 for cur, t in zip(q, self._joint_torque)]
        q = [_clamp(v, lo, hi) for v, (lo, hi) in zip(q, self.JOINT_LIMITS)]
        self._set_joint_vector(q)

    def apply_command(
        self,
        cmd: Dict[str, Any],
        scene_objects: Optional[Dict[str, Any]] = None,
        arm_ee_pos: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Execute high-level desktop robot action, velocity, head pose, gaze, emotion, or beak."""
        if "visible" in cmd:
            self.visible = bool(cmd["visible"])
        if cmd.get("estop"):
            self.emergency_stop()
            return {"ok": True, "note": self.last_status_note, "state": self.get_state()}

        self.estop_active = False
        duration = float(cmd.get("duration", 2.0))
        action = str(cmd.get("action", "")).strip().lower()

        if action in ("joint_position", "joint_velocity", "torque"):
            if self.driver is not None:
                return {"ok": False, "error": "raw_joint_control_requires_simulation_driver", "state": self.get_state()}
            key = {"joint_position": "q_target", "joint_velocity": "qdot", "torque": "torque"}[action]
            raw = cmd.get(key, cmd.get("values"))
            if not isinstance(raw, list) or len(raw) != len(self.JOINT_NAMES):
                return {"ok": False, "error": "invalid_joint_vector", "expected": len(self.JOINT_NAMES), "state": self.get_state()}
            self._joint_control_mode = action
            if action == "joint_position":
                self._joint_target = [_clamp(float(v), lo, hi) for v, (lo, hi) in zip(raw, self.JOINT_LIMITS)]
            elif action == "joint_velocity":
                self._joint_velocity = [_clamp(float(v), -3.0, 3.0) for v in raw]
            else:
                clipped = [_clamp(float(v), lo, hi) for v, (lo, hi) in zip(raw, self.JOINT_LIMITS)]
                self._joint_torque = [_clamp(v, -2.0, 2.0) for v in clipped]
            self.active_behavior = "joint_control"
            self._behavior_timer = max(0.0, duration)
            self.last_status_note = f"simulation low-level control: {action}"
            return {"ok": True, "action": action, "joint_names": list(self.JOINT_NAMES), "state": self.get_state()}

        if "emotion" in cmd and str(cmd["emotion"]).lower() in EMOTION_COLORS:
            self.emotion = str(cmd["emotion"]).lower()

        if "beak" in cmd:
            self.beak = _clamp(float(cmd["beak"]), 0.0, 1.0)

        if isinstance(cmd.get("head"), list) and len(cmd["head"]) >= 3:
            h = cmd["head"]
            self.look_at_target = None
            self.head_targets = [
                _clamp(float(h[0]), -0.45, 0.45),
                _clamp(float(h[1]), -0.55, 0.55),
                _clamp(float(h[2]), -0.95, 0.95),
                _clamp(float(h[3]) if len(h) > 3 else 0.0, -0.45, 0.45),
            ]

        if cmd.get("colorway"):
            raw_cw = str(cmd["colorway"]).strip().lower()
            cw_map = {
                "classic": "classic", "cream": "classic",
                "charcoal": "charcoal", "graphite": "charcoal",
                "purple": "purple", "lavender": "purple",
                "blue": "blue", "sky": "blue",
            }
            if raw_cw in cw_map:
                self.colorway = cw_map[raw_cw]
                label_map = {"classic": "Cream 奶油白", "charcoal": "Graphite 石墨灰", "purple": "Lavender 薰衣草", "blue": "Sky 天空蓝"}
                self.last_status_note = f"Microduck 外壳配色切换为 {label_map[self.colorway]}"
                if not action:
                    return {"ok": True, "colorway": self.colorway, "note": self.last_status_note, "state": self.get_state()}

        if isinstance(cmd.get("vel"), list) and len(cmd["vel"]) >= 3:
            self.active_behavior = "velocity"
            self._behavior_timer = max(0.3, duration)
            self._nav_goal = None
            self.cmd_vel = [
                _clamp(float(cmd["vel"][0]), -self.safety.max_vx_mps, self.safety.max_vx_mps),
                _clamp(float(cmd["vel"][1]), -self.safety.max_vy_mps, self.safety.max_vy_mps),
                _clamp(float(cmd["vel"][2]), -self.safety.max_wz_rps, self.safety.max_wz_rps),
            ]
            self.last_status_note = f"小黄鸭速度控制 vx={self.cmd_vel[0]:.2f}, vy={self.cmd_vel[1]:.2f}, wz={self.cmd_vel[2]:.2f}"
            return {"ok": True, "note": self.last_status_note, "state": self.get_state()}

        if action in ("stop", "halt", "stand", "idle"):
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.active_behavior = "idle"
            self._behavior_timer = 0.0
            self._nav_goal = None
            self.emotion = "neutral"
            self.gait_state = "idle"
            self.beak = 0.0
            self.last_status_note = "小黄鸭已平稳立正待命"
        elif action == "walk_forward":
            self.active_behavior = "velocity"
            self._behavior_timer = max(0.8, duration)
            self._nav_goal = None
            self.cmd_vel = [min(0.14, self.safety.max_vx_mps), 0.0, 0.0]
            self.emotion = "happy"
            self.last_status_note = "小黄鸭启动 Isaac Lab 双足前进步态"
        elif action == "walk_backward":
            self.active_behavior = "velocity"
            self._behavior_timer = max(0.8, duration)
            self._nav_goal = None
            self.cmd_vel = [-min(0.11, self.safety.max_vx_mps), 0.0, 0.0]
            self.emotion = "curious"
            self.last_status_note = "小黄鸭后退步态中"
        elif action == "turn_left":
            self.active_behavior = "velocity"
            self._behavior_timer = max(0.7, duration)
            self._nav_goal = None
            self.cmd_vel = [0.0, 0.0, min(1.15, self.safety.max_wz_rps)]
            self.emotion = "curious"
            self.last_status_note = "小黄鸭原地左转"
        elif action == "turn_right":
            self.active_behavior = "velocity"
            self._behavior_timer = max(0.7, duration)
            self._nav_goal = None
            self.cmd_vel = [0.0, 0.0, -min(1.15, self.safety.max_wz_rps)]
            self.emotion = "curious"
            self.last_status_note = "小黄鸭原地右转"
        elif action == "spin":
            self.active_behavior = "velocity"
            self._behavior_timer = 3.2
            self._nav_goal = None
            self.cmd_vel = [0.0, 0.0, min(1.45, self.safety.max_wz_rps)]
            self.emotion = "excited"
            self.last_status_note = "小黄鸭开心原地转圈"
        elif action in ("greet", "hello", "wave"):
            self.active_behavior = "greet"
            self._behavior_timer = 2.8
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "happy"
            self.last_status_note = "Microduck 抬头张合鸭嘴打招呼（Quack!）"
        elif action in ("dance", "happy"):
            self.active_behavior = "dance"
            self._behavior_timer = 3.6
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "excited"
            self.last_status_note = "小黄鸭开心律动摇摆中！"
        elif action == "nod":
            self.active_behavior = "nod"
            self._behavior_timer = 1.8
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "happy"
            self.last_status_note = "小黄鸭点头确认"
        elif action == "shake_head":
            self.active_behavior = "shake_head"
            self._behavior_timer = 1.8
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "curious"
            self.last_status_note = "小黄鸭摇头示意"
        elif action == "quack":
            self.active_behavior = "quack"
            self._behavior_timer = 1.6
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "excited"
            self.last_status_note = "小黄鸭张合鸭嘴嘎嘎发声！"
        elif action == "crouch":
            self.active_behavior = "crouch"
            self._behavior_timer = 3.5
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "sleepy"
            self.last_status_note = "小黄鸭屈膝下蹲低重心休整"
        elif action == "curious":
            self.active_behavior = "curious"
            self._behavior_timer = 3.0
            self._behavior_phase = 0.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "curious"
            self.last_status_note = "小黄鸭歪头好奇观察桌面"
        elif action == "look_at":
            target_id = str(cmd.get("target", "red_mug"))
            self.look_at_target = target_id
            self.active_behavior = "look_at"
            self._behavior_timer = 5.0
            self.cmd_vel = [0.0, 0.0, 0.0]
            self.emotion = "curious"
            if target_id == "arm_ee" and arm_ee_pos:
                self.look_at_pos = list(arm_ee_pos)
                self.last_status_note = "小黄鸭视觉凝视追踪机械臂末端"
            elif scene_objects and target_id in scene_objects:
                obj = scene_objects[target_id]
                self.look_at_pos = list(obj["pos"]) if isinstance(obj, dict) else list(obj.pos)
                label = obj["name_zh"] if isinstance(obj, dict) else obj.name_zh
                self.last_status_note = f"小黄鸭转头注视目标「{label}」"
            else:
                self.look_at_pos = [0.0, 0.0, 0.08]
                self.last_status_note = f"小黄鸭转头观察目标 ({target_id})"
        elif action == "home":
            self.active_behavior = "navigate"
            self._nav_goal = list(self.HOME_POS)
            self._behavior_timer = 6.0
            self.emotion = "neutral"
            self.last_status_note = "小黄鸭自主步行返回桌面初始位"
        elif action == "walk_to" and isinstance(cmd.get("target_pos"), list) and len(cmd["target_pos"]) >= 2:
            gx = _clamp(float(cmd["target_pos"][0]), self.safety.x_bounds[0], self.safety.x_bounds[1])
            gy = _clamp(float(cmd["target_pos"][1]), self.safety.y_bounds[0], self.safety.y_bounds[1])
            self.active_behavior = "navigate"
            self._nav_goal = [gx, gy, 0.0]
            self._nav_waypoints = []
            self._behavior_timer = max(6.0, duration)
            self.emotion = "happy"
            self.last_status_note = f"小黄鸭步行前往桌面坐标 ({gx:.2f}, {gy:.2f})"
        elif action == "walk_to_object":
            target_id = str(cmd.get("target", "red_mug"))
            if scene_objects and target_id in scene_objects:
                obj = scene_objects[target_id]
                opos = list(obj["pos"]) if isinstance(obj, dict) else list(obj.pos)
                label = obj["name_zh"] if isinstance(obj, dict) else obj.name_zh
                # Stand politely 13cm beside the object without knocking it over
                dx_o = self.pos[0] - opos[0]
                dy_o = self.pos[1] - opos[1]
                d_o = math.hypot(dx_o, dy_o) or 1.0
                gx = _clamp(opos[0] + (dx_o / d_o) * 0.13, self.safety.x_bounds[0], self.safety.x_bounds[1])
                gy = _clamp(opos[1] + (dy_o / d_o) * 0.13, self.safety.y_bounds[0], self.safety.y_bounds[1])
                self.active_behavior = "navigate"
                self._nav_goal = [gx, gy, 0.0]
                self._nav_waypoints = []
                self.look_at_target = target_id
                self._behavior_timer = 7.0
                self.emotion = "curious"
                self.last_status_note = f"小黄鸭自主步行前往「{label}」旁 ({gx:.2f}, {gy:.2f})"
            else:
                self.last_status_note = f"未找到物体 {target_id}，小黄鸭保持原地"
        elif action in ("follow_waypoints", "circle", "square", "triangle", "figure8"):
            from .motion_composer import generate_mobile_waypoints

            wps = cmd.get("waypoints")
            if isinstance(wps, list) and wps:
                clean_wps = [
                    [
                        _clamp(float(p[0]), self.safety.x_bounds[0], self.safety.x_bounds[1]),
                        _clamp(float(p[1]), self.safety.y_bounds[0], self.safety.y_bounds[1]),
                    ]
                    for p in wps[:24]
                    if isinstance(p, (list, tuple)) and len(p) >= 2
                ]
            else:
                rad = float(cmd.get("radius", 0.12) or 0.12)
                cx = float(cmd.get("center", [0.0, 0.0])[0]) if isinstance(cmd.get("center"), list) else self.pos[0] * 0.5
                cy = float(cmd.get("center", [0.0, 0.0])[1]) if isinstance(cmd.get("center"), list) else self.pos[1] * 0.5
                clean_wps = generate_mobile_waypoints(action, (cx, cy), rad, self.safety.x_bounds, self.safety.y_bounds)
            if clean_wps:
                self._nav_waypoints = clean_wps[1:]
                self._nav_goal = [clean_wps[0][0], clean_wps[0][1], 0.0]
                self.active_behavior = "navigate"
                self._behavior_timer = max(14.0, len(clean_wps) * 2.5)
                self.emotion = "happy"
                self.last_status_note = f"小黄鸭启动自定义路径「{action}」（{len(clean_wps)} 个桌面航点）"

        return {"ok": True, "action": action, "note": self.last_status_note, "state": self.get_state()}

    def _compute_tof_distance(self, scene_objects: Optional[Dict[str, Any]]) -> float:
        """Compute synthetic 8x8 ToF front ray distance to tabletop edges & nearest object."""
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        best = 0.85
        # Distance to table geofence walls
        for wall_x in self.safety.x_bounds:
            if abs(fx) > 1e-4:
                t = (wall_x - self.pos[0]) / fx
                if 0.02 < t < best:
                    best = t
        for wall_y in self.safety.y_bounds:
            if abs(fy) > 1e-4:
                t = (wall_y - self.pos[1]) / fy
                if 0.02 < t < best:
                    best = t
        # Distance to tabletop objects within 28-deg front cone
        if scene_objects:
            for obj in scene_objects.values():
                opos = obj["pos"] if isinstance(obj, dict) else obj.pos
                orad = obj["radius"] if isinstance(obj, dict) else obj.radius
                dx, dy = opos[0] - self.pos[0], opos[1] - self.pos[1]
                dist = math.hypot(dx, dy)
                if dist > 0.03:
                    dot = (dx * fx + dy * fy) / dist
                    if dot > 0.88:
                        best = min(best, max(0.03, dist - orad - 0.05))
        return round(best, 3)

    def step(
        self,
        dt: float,
        scene_objects: Optional[Dict[str, Any]] = None,
        arm_ee_pos: Optional[List[float]] = None,
        arm_estop: bool = False,
    ) -> Dict[str, Any]:
        """Advance 15-DOF bipedal Microduck kinematics, gait, gaze, sensors, and real hardware."""
        if arm_estop and not self.estop_active:
            self.emergency_stop()
        elif not arm_estop and self.estop_active:
            self.estop_active = False
            self.active_behavior = "idle"
            self.gait_state = "idle"
            self.emotion = "neutral"

        if self.estop_active:
            return self.get_state()

        if self.active_behavior == "joint_control":
            self._step_raw_joint_control(dt)

        self._behavior_phase += dt
        if self._behavior_timer > 0.0:
            self._behavior_timer = max(0.0, self._behavior_timer - dt)
            if self._behavior_timer <= 0.0 and self.active_behavior != "idle":
                self.active_behavior = "idle"
                self.cmd_vel = [0.0, 0.0, 0.0]
                self._nav_goal = None
                self.beak = 0.0
                if self.emotion not in ("neutral",):
                    self.emotion = "neutral"

        # Autonomous point-to-point & multi-waypoint desktop navigation (home / walk_to / follow_waypoints)
        if self.active_behavior == "navigate" and self._nav_goal is not None:
            dx = self._nav_goal[0] - self.pos[0]
            dy = self._nav_goal[1] - self.pos[1]
            dist = math.hypot(dx, dy)
            if dist < 0.030:
                if self._nav_waypoints:
                    nxt = self._nav_waypoints.pop(0)
                    self._nav_goal = [float(nxt[0]), float(nxt[1]), 0.0]
                else:
                    yaw_err = _wrap_angle(self.HOME_YAW - self.yaw)
                    if abs(yaw_err) < 0.08:
                        self.cmd_vel = [0.0, 0.0, 0.0]
                        self.active_behavior = "idle"
                        self._nav_goal = None
                        self._behavior_timer = 0.0
                    else:
                        self.cmd_vel = [0.0, 0.0, _clamp(yaw_err * 2.2, -1.2, 1.2)]
            else:
                goal_yaw = math.atan2(dy, dx)
                yaw_err = _wrap_angle(goal_yaw - self.yaw)
                if abs(yaw_err) > 0.35:
                    self.cmd_vel = [0.03, 0.0, _clamp(yaw_err * 2.4, -1.35, 1.35)]
                else:
                    self.cmd_vel = [min(0.15, dist * 1.4), 0.0, _clamp(yaw_err * 2.0, -1.0, 1.0)]

        # Smooth velocity response
        for i in range(3):
            self.vel[i] += (self.cmd_vel[i] - self.vel[i]) * min(1.0, dt * 8.0)

        speed_lin = math.hypot(self.vel[0], self.vel[1])
        speed_ang = abs(self.vel[2])

        # Integrate planar bipedal position within tabletop geofence & arm-base clearance
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        nx = self.pos[0] + (self.vel[0] * c - self.vel[1] * s) * dt
        ny = self.pos[1] + (self.vel[0] * s + self.vel[1] * c) * dt
        nx = _clamp(nx, self.safety.x_bounds[0], self.safety.x_bounds[1])
        ny = _clamp(ny, self.safety.y_bounds[0], self.safety.y_bounds[1])
        # Keep safe clearance from Franka Panda base when in tabletop lab mode
        if (self._terrain is None or self._terrain.spec.table_visible) and math.hypot(nx - 0.0, ny - (-0.34)) < self.safety.min_arm_base_clearance:
            ny = max(ny, -0.14)
        self.pos[0], self.pos[1] = nx, ny
        if self._terrain is not None:
            self.pos[2] = self._terrain.height_at(nx, ny, channel="desktop_robot")
        self.yaw = _wrap_angle(self.yaw + self.vel[2] * dt)

        # Bipedal gait oscillator -> 10-DOF leg kinematics + body sway + foot contacts
        base_h = 0.125
        roll_t = 0.0
        pitch_t = 0.0
        target_ant = [0.22, 0.22]
        target_beak = 0.0

        if self.active_behavior == "joint_control":
            self.gait_state = "joint_control"
            self.foot_contacts = {"left": True, "right": True}
            base_h = max(0.06, self.body_height)
            roll_t = self.body_roll
            pitch_t = self.body_pitch
        elif speed_lin > 0.015 or speed_ang > 0.08:
            self.gait_state = "walking" if speed_lin > 0.015 else "turning"
            freq = 3.2 + 4.0 * speed_lin + 0.6 * speed_ang
            self.gait_phase = (self.gait_phase + dt * freq * 2.0 * math.pi) % (2.0 * math.pi)
            swing = math.sin(self.gait_phase)
            lift_l = max(0.0, math.sin(self.gait_phase))
            lift_r = max(0.0, math.sin(self.gait_phase + math.pi))
            stride = _clamp(self.vel[0] * 2.6, -0.45, 0.45)
            turn_yaw = _clamp(self.vel[2] * 0.22, -0.32, 0.32)

            # Left leg: hip_yaw, hip_roll, hip_pitch, knee, ankle
            self.leg_joints = [
                round(turn_yaw * swing, 3),
                round(0.09 * swing, 3),
                round(-0.26 + stride * swing + 0.32 * lift_l, 3),
                round(0.54 + 0.48 * lift_l, 3),
                round(-0.28 - 0.20 * lift_l, 3),
                # Right leg
                round(-turn_yaw * swing, 3),
                round(0.09 * swing, 3),
                round(-0.26 - stride * swing + 0.32 * lift_r, 3),
                round(0.54 + 0.48 * lift_r, 3),
                round(-0.28 - 0.20 * lift_r, 3),
            ]
            roll_t = -0.10 * swing
            pitch_t = 0.07 * (self.vel[0] / max(self.safety.max_vx_mps, 0.1))
            base_h = 0.123 + 0.008 * abs(math.cos(self.gait_phase))
            self.foot_contacts = {"left": lift_l < 0.22, "right": lift_r < 0.22}
            target_ant = [0.28 + 0.15 * swing, 0.28 - 0.15 * swing]
        elif self.active_behavior == "dance":
            self.gait_state = "dancing"
            p = self._behavior_phase * 7.2
            sway = math.sin(p)
            bounce = abs(math.sin(p))
            base_h = 0.112 + 0.022 * bounce
            roll_t = 0.19 * sway
            self.leg_joints = [
                0.0, round(0.16 * sway, 3), round(-0.34 - 0.18 * (1 - bounce), 3), round(0.68 + 0.36 * (1 - bounce), 3), round(-0.34 - 0.18 * (1 - bounce), 3),
                0.0, round(0.16 * sway, 3), round(-0.34 - 0.18 * (1 - bounce), 3), round(0.68 + 0.36 * (1 - bounce), 3), round(-0.34 - 0.18 * (1 - bounce), 3),
            ]
            self.head_targets = [0.10 * sway, -0.12 + 0.18 * bounce, 0.35 * sway, 0.22 * sway]
            target_ant = [0.45 + 0.40 * sway, 0.45 - 0.40 * sway]
            target_beak = 0.55 * bounce
            self.foot_contacts = {"left": True, "right": True}
        elif self.active_behavior == "crouch":
            self.gait_state = "crouching"
            base_h = 0.088
            self.leg_joints = [0.0, 0.0, -0.58, 1.16, -0.58, 0.0, 0.0, -0.58, 1.16, -0.58]
            self.head_targets = [0.22, 0.15, 0.0, 0.0]
            target_ant = [-0.35, -0.35]
            self.foot_contacts = {"left": True, "right": True}
        else:
            self.gait_state = self.active_behavior if self.active_behavior != "idle" else "idle"
            # Subtle alive breathing idle stance
            breath = math.sin(self._behavior_phase * 2.2)
            base_h = 0.125 + 0.0025 * breath
            self.leg_joints = [0.0, 0.0, -0.24, 0.48, -0.24, 0.0, 0.0, -0.24, 0.48, -0.24]
            self.foot_contacts = {"left": True, "right": True}
            target_ant = [0.24 + 0.06 * breath, 0.24 - 0.06 * breath]

        # Behavior-specific head / beak / antenna expressions
        if self.active_behavior == "greet":
            p = self._behavior_phase * 8.0
            self.head_targets = [-0.08, -0.18, 0.22 * math.sin(p * 0.5), 0.14 * math.sin(p * 0.5)]
            target_ant = [0.65 + 0.25 * math.sin(p), 0.65 - 0.25 * math.sin(p)]
            target_beak = max(0.0, 0.78 * math.sin(p * 1.1))
        elif self.active_behavior == "nod":
            p = self._behavior_phase * 9.0
            self.head_targets = [0.16 * math.sin(p), 0.30 * math.sin(p), 0.0, 0.0]
            target_ant = [0.42, 0.42]
        elif self.active_behavior == "shake_head":
            p = self._behavior_phase * 10.0
            self.head_targets = [0.0, 0.0, 0.55 * math.sin(p), 0.08 * math.sin(p)]
            target_ant = [-0.1, -0.1]
        elif self.active_behavior == "quack":
            p = self._behavior_phase * 14.0
            self.head_targets = [-0.10, -0.16 + 0.08 * math.sin(p), 0.0, 0.0]
            target_beak = 0.5 + 0.48 * math.sin(p)
            target_ant = [0.62, 0.62]
        elif self.active_behavior == "curious":
            self.head_targets = [-0.05, -0.06, 0.28, 0.34]
            target_ant = [0.75, -0.15]
        elif self.active_behavior == "look_at":
            # Refresh live target position if tracking a movable tabletop object or Franka EE
            if self.look_at_target == "arm_ee" and arm_ee_pos:
                self.look_at_pos = list(arm_ee_pos)
            elif scene_objects and self.look_at_target in scene_objects:
                obj = scene_objects[self.look_at_target]
                self.look_at_pos = list(obj["pos"]) if isinstance(obj, dict) else list(obj.pos)
            if self.look_at_pos is not None:
                dx = self.look_at_pos[0] - self.pos[0]
                dy = self.look_at_pos[1] - self.pos[1]
                dz = self.look_at_pos[2] - (self.body_height + 0.095)
                rel_yaw = _wrap_angle(math.atan2(dy, dx) - self.yaw)
                horiz = max(0.05, math.hypot(dx, dy))
                rel_pitch = -math.atan2(dz, horiz)
                self.head_targets = [
                    _clamp(rel_pitch * 0.4, -0.35, 0.35),
                    _clamp(rel_pitch * 0.7, -0.50, 0.50),
                    _clamp(rel_yaw, -0.95, 0.95),
                    _clamp(rel_yaw * 0.18, -0.25, 0.25),
                ]
                target_ant = [0.55, 0.42]
        elif self.active_behavior == "idle" and speed_lin < 0.01 and speed_ang < 0.05:
            # Gentle ambient curiosity scan
            self.head_targets = [0.0, -0.04, 0.14 * math.sin(self._behavior_phase * 0.6), 0.04 * math.sin(self._behavior_phase * 0.9)]

        # Smoothly interpolate body height, roll/pitch, head, antennas, beak
        alpha = min(1.0, dt * 10.0)
        self.body_height += (base_h - self.body_height) * alpha
        self.body_roll += (roll_t - self.body_roll) * alpha
        self.body_pitch += (pitch_t - self.body_pitch) * alpha
        for i in range(4):
            self.head_joints[i] += (self.head_targets[i] - self.head_joints[i]) * alpha
        for i in range(2):
            self.antennas[i] += (target_ant[i] - self.antennas[i]) * alpha
        self.beak += (target_beak - self.beak) * min(1.0, dt * 14.0)

        # Update onboard sensors
        self.tof_front_m = self._compute_tof_distance(scene_objects)
        self.imu = {
            "roll_deg": round(math.degrees(self.body_roll), 2),
            "pitch_deg": round(math.degrees(self.body_pitch), 2),
            "yaw_deg": round(math.degrees(self.yaw), 1),
            "gyro_z": round(self.vel[2], 3),
        }
        # Tiny realistic battery drain during active walking
        drain = (0.004 if speed_lin > 0.01 else 0.0005) * dt
        self.battery_pct = max(12.0, self.battery_pct - drain)
        self.voltage_v = round(6.8 + 1.55 * (self.battery_pct / 100.0), 2)

        # Sync with real physical Microduck / Reachy Mini / DeskPet hardware bridge if connected
        if self.driver is not None and self.driver.connected:
            tel = self.driver.send_command(self.get_state())
            if isinstance(tel, dict):
                if isinstance(tel.get("imu"), dict):
                    self.imu.update(tel["imu"])
                if "battery_pct" in tel:
                    self.battery_pct = float(tel["battery_pct"])
                if "tof_front_m" in tel:
                    self.tof_front_m = float(tel["tof_front_m"])

        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "visible": self.visible,
            "driver": self.active_mode,
            "model": "NVIDIA Microduck / Open Duck Mini (15-DOF)"
            if "microduck" in self.active_mode
            else ("Reachy Mini (6-DOF Head)" if "reachy" in self.active_mode else "Desktop Companion Robot"),
            "connected": self.driver.connected if self.driver else True,
            "pos": [round(v, 4) for v in self.pos],
            "yaw": round(self.yaw, 4),
            "body_height": round(self.body_height, 4),
            "body_roll": round(self.body_roll, 4),
            "body_pitch": round(self.body_pitch, 4),
            "vel": [round(v, 4) for v in self.vel],
            "gait_state": self.gait_state,
            "active_behavior": self.active_behavior,
            "leg_joints": [round(v, 3) for v in self.leg_joints],
            "head_joints": [round(v, 3) for v in self.head_joints],
            "antennas": [round(v, 3) for v in self.antennas],
            "beak": round(self.beak, 3),
            "joint_names": list(self.JOINT_NAMES),
            "joint_state": [round(v, 4) for v in self._get_joint_vector()],
            "joint_control_mode": self._joint_control_mode,
            "colorway": self.colorway,
            "emotion": self.emotion,
            "emotion_color": EMOTION_COLORS.get(self.emotion, "#38bdf8"),
            "look_at_target": self.look_at_target,
            "look_at_pos": [round(v, 4) for v in self.look_at_pos] if self.look_at_pos else None,
            "imu": dict(self.imu),
            "foot_contacts": dict(self.foot_contacts),
            "tof_front_m": self.tof_front_m,
            "battery_pct": round(self.battery_pct, 1),
            "voltage_v": self.voltage_v,
            "policy_mode": self.policy_mode,
            "estop": self.estop_active,
            "status_note": self.last_status_note,
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active_mode": self.active_mode,
            "connected": self.driver.connected if self.driver else True,
            "visible": self.visible,
            "safety_max_vx_mps": self.safety.max_vx_mps,
            "driver": self.driver.status() if self.driver else {"driver": "microduck_sim", "connected": True},
            "state": self.get_state(),
        }
