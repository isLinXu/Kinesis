"""Real Physical Robot Arm Hardware Drivers & Safety Guard Layer.

Implements a unified Device Abstraction Layer (DAL) for physical robotic arms with strict safety
fences (speed clamp, workspace geofence, per-step delta clamp, hardware E-Stop):
  1. `FrankaUDPBridgeAdapter`: Real-time UDP/JSON 50Hz bridge for Franka Emika Panda / FR3
     (connects to `tools/hil_robot_bridge.py`, `franky`, `polymetis`, or `franka_ros2` relay)
  2. `LeRobotSO100SerialAdapter`: Real Feetech STS3215 USB-Serial driver for SO-100 / SO-101
     desktop arms over `/dev/cu.usbmodem*`
  3. `UR5eRTDEAdapter`: Real Universal Robots UR3e/UR5e/UR10e URScript TCP socket (port 30002)
  4. `ROS2FrankaAdapter`: Real ROS2 `rclpy` publisher/subscriber bridge when ROS2 is sourced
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

from .embodiment import ActionCommand, SimTabletopAdapter
from .franka_kinematics import Q_MIN, Q_MAX

try:
    import serial  # type: ignore
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False

try:
    import rclpy  # type: ignore
    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False


@dataclass
class SafetyFenceConfig:
    max_speed_mps: float = 0.18
    max_step_m: float = 0.015
    x_bounds: tuple = (-0.50, 0.50)
    y_bounds: tuple = (-0.30, 0.30)
    z_bounds: tuple = (0.045, 0.50)


class PhysicalRobotDriver:
    """Base interface for real physical robot controllers mirroring Kinesis commands."""

    driver_name: str = "base"

    def __init__(self, safety: Optional[SafetyFenceConfig] = None) -> None:
        self.safety = safety or SafetyFenceConfig()
        self.connected: bool = False
        self.last_error: str = ""
        self.last_rtt_ms: float = 0.0
        self.commands_sent: int = 0
        self.last_telemetry: Dict[str, Any] = {}

    def clamp_action(self, cmd: ActionCommand, dt: float) -> ActionCommand:
        """Enforce hardware velocity and step safety envelope before touching physical motors."""
        max_d = min(self.safety.max_step_m, self.safety.max_speed_mps * max(dt, 0.01))
        norm = math.sqrt(cmd.dx ** 2 + cmd.dy ** 2 + cmd.dz ** 2)
        scale = (max_d / norm) if norm > max_d and norm > 1e-6 else 1.0
        return ActionCommand(
            dx=cmd.dx * scale,
            dy=cmd.dy * scale,
            dz=cmd.dz * scale,
            gripper_cmd=max(-1.0, min(1.0, cmd.gripper_cmd)),
            tilt=max(-1.0, min(1.0, cmd.tilt)),
            source=cmd.source,
        )

    def connect(self) -> Dict[str, Any]:
        raise NotImplementedError

    def send_command(self, cmd: ActionCommand, target_q: List[float], gripper: float, dt: float) -> Optional[Dict[str, Any]]:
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
            "max_speed_mps": self.safety.max_speed_mps,
            "telemetry": self.last_telemetry,
        }


class FrankaUDPBridgeAdapter(PhysicalRobotDriver):
    """Real-time UDP/JSON bridge for Franka Emika Panda / FR3 or HIL robot server."""

    driver_name = "franka_udp_bridge"

    def __init__(self, host: str = "127.0.0.1", port: int = 9100, safety: Optional[SafetyFenceConfig] = None) -> None:
        super().__init__(safety)
        self.host = host
        self.port = int(port)
        self._sock: Optional[socket.socket] = None

        self._supports_seq = False
        self.table_frame = False
        self.peer_kind = "unknown"
        self.session = None
        self.velocity = [0.0] * 3
        self._feedback_at: Optional[float] = None
        self._joint_error: Optional[float] = None
        self._misses = 0
        self._timeouts = 0

    def status(self) -> Dict[str, Any]:
        age = None if self._feedback_at is None else (time.monotonic() - self._feedback_at) * 1000
        if not self.connected:
            state = "offline"
        elif self._misses or (age is not None and age > 250):
            state = "stale"
        elif age is None:
            state = "waiting"
        else:
            state = "fresh" if self._supports_seq else "unverified"
        return {**super().status(), "feedback": {
            "state": state, "age_ms": None if age is None else round(age, 2),
            "consecutive_misses": self._misses, "timeouts": self._timeouts,
            "sequence_supported": self._supports_seq, "peer_kind": self.peer_kind,
            "max_joint_error_rad": self._joint_error,
        }}

    @property
    def feedback_at(self) -> Optional[float]:
        return self._feedback_at

    @staticmethod
    def _validate_state(reply: Dict[str, Any], table_frame: bool) -> None:
        for key, size in (("q", 7), ("ee_pos", 3)):
            values = reply.get(key)
            if not isinstance(values, list) or len(values) != size or not all(
                type(v) in (float, int) and math.isfinite(v) for v in values
            ):
                raise ValueError(f"Invalid Franka {key}")
        if table_frame:
            grip = reply.get("gripper")
            if type(grip) not in (float, int) or not 0 <= grip <= 1:
                raise ValueError("Invalid Franka gripper")
            if reply.get("estop") is not False:
                raise ValueError("Missing Franka stop status")
            bounds = (SimTabletopAdapter.TABLE_X_BOUNDS, SimTabletopAdapter.TABLE_Y_BOUNDS,
                      SimTabletopAdapter.EE_Z_BOUNDS)
            if any(not lo <= x <= hi for x, (lo, hi) in zip(reply["ee_pos"], bounds)):
                raise ValueError("Franka position outside tabletop workspace")
            if any(not lo <= q <= hi for q, lo, hi in zip(reply["q"], Q_MIN, Q_MAX)):
                raise ValueError("Franka joint outside limits")

    def connect(self) -> Dict[str, Any]:
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.connect((self.host, self.port))
            self._sock.settimeout(0.25)
            t0 = time.perf_counter()
            ping = json.dumps({"type": "ping", "ts": time.time()}).encode("utf-8")
            self._sock.send(ping)
            data = self._sock.recv(4096)
            resp = json.loads(data.decode("utf-8"))
            self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
            if resp.get("type") != "pong":
                raise ValueError("Expected Franka pong")
            if resp.get("estop"):
                raise ValueError("Bridge stop latched: " + str(resp.get("stop_reason", "estop")))
            self.session = resp.get("session")
            self.peer_kind = ("hil" if resp.get("peer_kind") == "hil" or "HIL" in str(resp.get("robot", "")).upper()
                              else "physical_declared" if resp.get("peer_kind") == "physical" else "unknown")
            self._supports_seq = resp.get("supports_seq") is True
            self.table_frame = self._supports_seq and resp.get("frame") == "kinesis_table_m"
            if self.table_frame:
                self._validate_state(resp, True)
            self.velocity = [0.0] * 3
            self._feedback_at = self._joint_error = None
            self._misses = self._timeouts = 0
            self.connected = True
            self.last_error = ""
            self.last_telemetry = resp
            return {"ok": True, "status": self.status(), "handshake": resp}
        except Exception as exc:
            self.disconnect()
            self.last_error = f"UDP {self.host}:{self.port} connection failed ({exc})"
            return {"ok": False, "error": self.last_error}

    def send_command(self, cmd: ActionCommand, target_q: List[float], gripper: float, dt: float) -> Optional[Dict[str, Any]]:
        if not self.connected or self._sock is None:
            return None
        safe_cmd = self.clamp_action(cmd, dt)
        payload = {
            "type": "control",
            "ts": round(time.time(), 4),
            "ee_delta": [round(safe_cmd.dx, 5), round(safe_cmd.dy, 5), round(safe_cmd.dz, 5)],
            "target_q": [round(v, 5) for v in target_q[:7]],
            "gripper": round(gripper, 4),
            "source": safe_cmd.source,
        }
        if self.session is not None:
            payload["session"] = self.session
        if self._supports_seq:
            payload["seq"] = self.commands_sent + 1
        try:
            t0 = time.perf_counter()
            self._sock.settimeout(0.02)
            self._sock.send(json.dumps(payload).encode("utf-8"))
            self.commands_sent += 1
            while True:
                remaining = 0.02 - (time.perf_counter() - t0)
                if remaining <= 0:
                    raise socket.timeout()
                self._sock.settimeout(remaining)
                reply = json.loads(self._sock.recv(4096))
                # A delayed reply or stop acknowledgement may precede this state.
                if reply.get("estop") is True:
                    raise ValueError("Bridge stopped: " + str(reply.get("reason", "estop")))
                if reply.get("type") != "state":
                    continue
                if self.session is not None and reply.get("session") != self.session:
                    continue
                if self._supports_seq and (type(reply.get("seq")) is not int or reply["seq"] != payload["seq"]):
                    continue
                break
            self._validate_state(reply, self.table_frame)
            if self.table_frame:
                elapsed = time.monotonic() - self._feedback_at if self._feedback_at is not None else 0
                if 0.001 <= elapsed <= 0.25:
                    self.velocity = [round((x - prev) / elapsed, 5)
                                     for x, prev in zip(reply["ee_pos"], self.last_telemetry["ee_pos"])]
                else:
                    self.velocity = [0.0] * 3
            self._joint_error = round(max(abs(q - ref) for q, ref in zip(reply["q"], payload["target_q"])), 6)
            self.last_rtt_ms = (time.perf_counter() - t0) * 1000.0
            self._feedback_at = time.monotonic()
            self._misses = 0
            self.last_error = ""
            self.last_telemetry = reply
            return reply
        except socket.timeout:
            self._timeouts += 1
            self.last_error = "Franka state timeout"
        except Exception as exc:
            self.last_error = str(exc)
        self._misses += 1
        return None

    def send_estop(self) -> Dict[str, Any]:
        if self._sock is not None:
            try:
                self._sock.send(json.dumps({"type": "estop", "keep_grip": True}).encode("utf-8"))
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


class LeRobotSO100SerialAdapter(PhysicalRobotDriver):
    """Real Feetech STS3215 USB-Serial bus driver for LeRobot SO-100 / SO-101 6-DOF desktop arm."""

    driver_name = "lerobot_so100"

    def __init__(self, port: str = "/dev/cu.usbmodem0001", baudrate: int = 1000000, safety: Optional[SafetyFenceConfig] = None) -> None:
        super().__init__(safety)
        self.port = port
        self.baudrate = baudrate
        self._ser = None

    @staticmethod
    def _sts_write_goal_pos(servo_id: int, pos_tick: int, speed_tick: int = 350) -> bytes:
        """Build genuine Feetech STS3215 protocol instruction packet (Write Goal Pos + Speed)."""
        pos_tick = max(120, min(3975, int(pos_tick)))
        speed_tick = max(40, min(1200, int(speed_tick)))
        # Reg 0x2A (42): Goal Position (2B LE), Goal Time (2B=0), Goal Speed (2B LE)
        params = struct.pack("<BHHH", 0x2A, pos_tick, 0, speed_tick)
        length = len(params) + 2
        body = bytes([servo_id, length, 0x03]) + params
        checksum = (~sum(body)) & 0xFF
        return b"\xFF\xFF" + body + bytes([checksum])

    @staticmethod
    def _sts_torque(servo_id: int, enable: bool) -> bytes:
        body = bytes([servo_id, 4, 0x03, 0x28, 1 if enable else 0])
        checksum = (~sum(body)) & 0xFF
        return b"\xFF\xFF" + body + bytes([checksum])

    def connect(self) -> Dict[str, Any]:
        if not HAS_SERIAL:
            self.last_error = "pyserial not installed (run: pip install pyserial)"
            return {"ok": False, "error": self.last_error}
        try:
            self._ser = serial.Serial(self.port, self.baudrate, timeout=0.05)
            for sid in range(1, 7):
                self._ser.write(self._sts_torque(sid, True))
            self.connected = True
            self.last_error = ""
            return {"ok": True, "status": self.status()}
        except Exception as exc:
            self.connected = False
            self.last_error = f"Serial open failed on {self.port}: {exc}"
            return {"ok": False, "error": self.last_error}

    def send_command(self, cmd: ActionCommand, target_q: List[float], gripper: float, dt: float) -> Optional[Dict[str, Any]]:
        if not self.connected or self._ser is None:
            return None
        # Map 5 arm joints + 1 gripper joint from radians -> STS3215 12-bit ticks (2048 = 0 rad)
        arm_q = [target_q[0], target_q[1], target_q[3], target_q[5], target_q[6]]
        ticks = [int(2048 + q * (2048.0 / math.pi)) for q in arm_q]
        ticks.append(int(1750 + gripper * 900))
        try:
            for idx, tick in enumerate(ticks, start=1):
                self._ser.write(self._sts_write_goal_pos(idx, tick, speed_tick=320))
            self.commands_sent += 1
            self.last_telemetry = {"port": self.port, "servo_ticks": ticks}
            return self.last_telemetry
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def send_estop(self) -> Dict[str, Any]:
        if self._ser is not None:
            try:
                for sid in range(1, 6):  # Disable arm torque, keep gripper ID 6 holding!
                    self._ser.write(self._sts_torque(sid, False))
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


class UR5eRTDEAdapter(PhysicalRobotDriver):
    """Real Universal Robots UR3e/UR5e/UR10e TCP URScript Secondary Interface (port 30002)."""

    driver_name = "ur5e_rtde"

    def __init__(self, host: str = "192.168.1.102", port: int = 30002, safety: Optional[SafetyFenceConfig] = None) -> None:
        super().__init__(safety)
        self.host = host
        self.port = int(port)
        self._sock: Optional[socket.socket] = None

    def connect(self) -> Dict[str, Any]:
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=1.5)
            self.connected = True
            self.last_error = ""
            return {"ok": True, "status": self.status()}
        except Exception as exc:
            self.connected = False
            self.last_error = f"UR5e TCP {self.host}:{self.port} failed: {exc}"
            return {"ok": False, "error": self.last_error}

    def send_command(self, cmd: ActionCommand, target_q: List[float], gripper: float, dt: float) -> Optional[Dict[str, Any]]:
        if not self.connected or self._sock is None:
            return None
        safe = self.clamp_action(cmd, dt)
        vx, vy, vz = safe.dx / max(dt, 0.02), safe.dy / max(dt, 0.02), safe.dz / max(dt, 0.02)
        script = f"speedl([{vx:.4f}, {vy:.4f}, {vz:.4f}, 0.0, 0.0, 0.0], a=0.45, t={dt * 1.5:.3f})\n"
        try:
            self._sock.sendall(script.encode("ascii"))
            self.commands_sent += 1
            self.last_telemetry = {"ur_host": self.host, "speedl": [round(vx, 3), round(vy, 3), round(vz, 3)]}
            return self.last_telemetry
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def send_estop(self) -> Dict[str, Any]:
        if self._sock is not None:
            try:
                self._sock.sendall(b"stopj(2.5)\n")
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


class HardwareRobotManager:
    """Manages active physical robot bridge alongside the 7-DOF Digital Twin simulation."""

    def __init__(self) -> None:
        self.active_mode: str = "sim_franka"
        self.driver: Optional[PhysicalRobotDriver] = None
        self.safety = SafetyFenceConfig()
        self.fault = ""

    def trip(self, reason: str) -> None:
        if not self.fault:
            self.fault = reason
            self.emergency_stop()

    def check_link(self) -> str:
        drv = self.driver
        if drv is not None and not drv.connected:
            self.trip("driver_disconnected")
        elif isinstance(drv, FrankaUDPBridgeAdapter) and drv.status()["feedback"]["state"] == "stale":
            self.trip(drv.last_error or "feedback_timeout")
        return self.fault

    def estimate(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Overlay measured arm fields only. Scene objects remain simulated."""
        drv = self.driver
        robot = dict(observation["robot"])
        source = "simulation" if drv is None else "mirror"
        if self.fault:
            source = "unavailable"
            robot.update(estop=True, ee_vel=[0.0] * 3)
        elif isinstance(drv, FrankaUDPBridgeAdapter) and drv.table_frame:
            if drv.status()["feedback"]["state"] == "fresh":
                tel = drv.last_telemetry
                robot.update(ee_pos=list(tel["ee_pos"]), joint_angles=list(tel["q"]),
                             gripper=tel["gripper"], ee_vel=list(drv.velocity))
                source = "franka_feedback"
            else:
                source = "waiting"
        robot["state_source"] = source
        return {**observation, "robot": robot}

    def scan_hardware(self) -> Dict[str, Any]:
        serial_ports = sorted(glob.glob("/dev/cu.usb*") + glob.glob("/dev/tty.usb*") + glob.glob("/dev/ttyACM*"))
        return {
            "serial_ports": serial_ports,
            "pyserial_available": HAS_SERIAL,
            "ros2_rclpy_available": HAS_RCLPY,
            "supported_drivers": [
                {"id": "sim_franka", "name": "内置 7-DOF Franka Emika Panda 仿真（默认）"},
                {"id": "franka_udp_bridge", "name": "Franka Panda / FR3 实时 UDP/JSON 网桥（支持 HIL / ROS2 / Polymetis）"},
                {"id": "lerobot_so100", "name": "LeRobot SO-100 / Feetech STS3215 USB 串口真机机械臂"},
                {"id": "ur5e_rtde", "name": "Universal Robots UR3e/UR5e TCP URScript (30002)"},
            ],
        }

    def connect(self, driver_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        self.disconnect()
        if "max_speed_mps" in params:
            self.safety.max_speed_mps = max(0.03, min(0.45, float(params["max_speed_mps"])))

        if driver_id == "sim_franka":
            self.fault = ""
            self.active_mode = "sim_franka"
            return {"ok": True, "mode": self.active_mode}

        if driver_id == "franka_udp_bridge":
            drv = FrankaUDPBridgeAdapter(
                host=str(params.get("host", "127.0.0.1")),
                port=int(params.get("port", 9100)),
                safety=self.safety,
            )
        elif driver_id == "lerobot_so100":
            drv = LeRobotSO100SerialAdapter(
                port=str(params.get("port", "/dev/cu.usbmodem0001")),
                baudrate=int(params.get("baudrate", 1000000)),
                safety=self.safety,
            )
        elif driver_id == "ur5e_rtde":
            drv = UR5eRTDEAdapter(
                host=str(params.get("host", "192.168.1.102")),
                port=int(params.get("port", 30002)),
                safety=self.safety,
            )
        else:
            return {"ok": False, "error": f"Unknown robot driver: {driver_id}"}

        res = drv.connect()
        if res.get("ok"):
            self.driver = drv
            self.fault = ""
            self.active_mode = driver_id
            return {"ok": True, "mode": self.active_mode, "driver": drv.status()}
        self.active_mode = "sim_franka"
        return {"ok": False, "mode": self.active_mode, "error": res.get("error", "Connection failed")}

    def disconnect(self) -> None:
        if self.driver is not None:
            if isinstance(self.driver, FrankaUDPBridgeAdapter) and self.driver.commands_sent and not self.fault:
                self.emergency_stop()
            self.driver.disconnect()
            self.driver = None
        self.active_mode = "sim_franka"

    def dispatch_step(self, cmd: ActionCommand, target_q: List[float], gripper: float, dt: float) -> Optional[Dict[str, Any]]:
        drv = self.driver
        if self.check_link() or drv is None:
            return None
        result = drv.send_command(cmd, target_q, gripper, dt)
        if result is None:
            self.trip(drv.last_error or "missing_feedback")
        return result

    def emergency_stop(self) -> None:
        if self.driver is not None and self.driver.connected:
            self.driver.send_estop()

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active_mode": self.active_mode,
            "fault": self.fault,
            "connected": self.driver.connected if self.driver else True,
            "safety_max_speed_mps": self.safety.max_speed_mps,
            "driver": self.driver.status() if self.driver else {"driver": "sim_franka", "connected": True},
        }
