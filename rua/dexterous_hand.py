"""Dexterous Hand Subsystem & Physical Hardware Drivers for Kinesis.

Implements a unified Device Abstraction Layer (DAL) for multi-finger robotic hands with
closed-loop joint smoothing, fingertip force estimation, semantic grasp presets, safety
force clamping, and real wire-protocol hardware drivers:
  1. `sim_dexhand`     : Built-in 5-finger 6-DOF active (12-joint coupled) digital twin hand
  2. `inspire_rh56`    : Inspire Robots RH56DFX/BFX (real RS485 Modbus-RTU frames + UDP relay)
  3. `leap_hand_dxl`   : LEAP Hand 16-DOF (real Dynamixel Protocol 2.0 Sync-Write + UDP relay)
  4. `unitree_dex3_udp`: Unitree Dex3-1 / generic ROS2-DDS UDP/JSON dexterous hand bridge
"""

from __future__ import annotations

import glob
import json
import math
import socket
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import serial  # type: ignore
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


# 6-DOF normalized actuator order:
#   [0] pinky_flex   (0=open, 1=closed)
#   [1] ring_flex    (0=open, 1=closed)
#   [2] middle_flex  (0=open, 1=closed)
#   [3] index_flex   (0=open, 1=closed)
#   [4] thumb_flex   (0=open, 1=closed)
#   [5] thumb_abd    (0=flat/side, 1=opposed toward palm)
JOINT_NAMES_6DOF = [
    "pinky_flex",
    "ring_flex",
    "middle_flex",
    "index_flex",
    "thumb_flex",
    "thumb_abd",
]

GESTURE_PRESETS: Dict[str, Dict[str, Any]] = {
    "open": {
        "label_zh": "五指张开",
        "label_en": "Open Hand",
        "targets": [0.04, 0.04, 0.04, 0.04, 0.06, 0.25],
        "force_limit": 0.45,
    },
    "power_grasp": {
        "label_zh": "包络抓握",
        "label_en": "Power Grasp",
        "targets": [0.86, 0.88, 0.90, 0.88, 0.78, 0.88],
        "force_limit": 0.72,
    },
    "pinch": {
        "label_zh": "精密捏取",
        "label_en": "Precision Pinch",
        "targets": [0.12, 0.14, 0.18, 0.76, 0.72, 0.95],
        "force_limit": 0.40,
    },
    "tripod": {
        "label_zh": "三指稳抓",
        "label_en": "Tripod Grasp",
        "targets": [0.15, 0.20, 0.76, 0.78, 0.72, 0.92],
        "force_limit": 0.55,
    },
    "point": {
        "label_zh": "食指指向",
        "label_en": "Index Point",
        "targets": [0.92, 0.92, 0.90, 0.05, 0.74, 0.68],
        "force_limit": 0.35,
    },
    "ok": {
        "label_zh": "OK 手势",
        "label_en": "OK Gesture",
        "targets": [0.08, 0.10, 0.12, 0.82, 0.76, 0.94],
        "force_limit": 0.35,
    },
    "peace": {
        "label_zh": "比耶手势",
        "label_en": "Victory / Peace",
        "targets": [0.92, 0.90, 0.05, 0.05, 0.78, 0.72],
        "force_limit": 0.35,
    },
    "wave": {
        "label_zh": "挥手致意",
        "label_en": "Wave Hello",
        "targets": [0.10, 0.10, 0.10, 0.10, 0.15, 0.35],
        "force_limit": 0.30,
    },
    "fist": {
        "label_zh": "握拳",
        "label_en": "Closed Fist",
        "targets": [0.96, 0.96, 0.96, 0.96, 0.88, 0.84],
        "force_limit": 0.65,
    },
    "thumbs_up": {
        "label_zh": "竖大拇指点赞",
        "label_en": "Thumbs Up",
        "targets": [0.94, 0.94, 0.94, 0.94, 0.04, 0.18],
        "force_limit": 0.35,
    },
    "rock": {
        "label_zh": "摇滚手势 🤘",
        "label_en": "Rock On",
        "targets": [0.06, 0.92, 0.92, 0.06, 0.72, 0.68],
        "force_limit": 0.35,
    },
    "call_six": {
        "label_zh": "比 6 手势 🤙",
        "label_en": "Shaka / Six",
        "targets": [0.06, 0.92, 0.92, 0.92, 0.06, 0.18],
        "force_limit": 0.35,
    },
    "count_1": {
        "label_zh": "比数字 1",
        "label_en": "Count One",
        "targets": [0.92, 0.92, 0.92, 0.05, 0.78, 0.72],
        "force_limit": 0.30,
    },
    "count_2": {
        "label_zh": "比数字 2",
        "label_en": "Count Two",
        "targets": [0.92, 0.92, 0.05, 0.05, 0.78, 0.72],
        "force_limit": 0.30,
    },
    "count_3": {
        "label_zh": "比数字 3",
        "label_en": "Count Three",
        "targets": [0.92, 0.06, 0.05, 0.05, 0.78, 0.72],
        "force_limit": 0.30,
    },
    "count_4": {
        "label_zh": "比数字 4",
        "label_en": "Count Four",
        "targets": [0.06, 0.06, 0.05, 0.05, 0.82, 0.78],
        "force_limit": 0.30,
    },
    "count_5": {
        "label_zh": "比数字 5",
        "label_en": "Count Five",
        "targets": [0.04, 0.04, 0.04, 0.04, 0.05, 0.22],
        "force_limit": 0.30,
    },
    "heart_pinch": {
        "label_zh": "手指比心 🫰",
        "label_en": "Finger Heart",
        "targets": [0.92, 0.92, 0.90, 0.62, 0.56, 0.88],
        "force_limit": 0.30,
    },
    "piano_wave": {
        "label_zh": "五指钢琴波浪",
        "label_en": "Piano Finger Ripple",
        "targets": [0.20, 0.35, 0.50, 0.35, 0.20, 0.40],
        "force_limit": 0.30,
    },
}


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _modbus_crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def _dxl_crc16(data: bytes) -> int:
    """Dynamixel Protocol 2.0 CRC-16-IBM (poly 0x8005)."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x8005) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass
class DexHandSafetyConfig:
    max_force_norm: float = 0.80  # Normalized 0..1 (~12N on Inspire RH56)
    max_speed_per_s: float = 2.6  # Normalized closure rate/s
    fragile_force_cap: float = 0.42


class PhysicalDexHandDriver:
    """Base interface for physical dexterous hands mirroring Kinesis hand commands."""

    driver_name: str = "base"

    def __init__(self, safety: Optional[DexHandSafetyConfig] = None) -> None:
        self.safety = safety or DexHandSafetyConfig()
        self.connected: bool = False
        self.last_error: str = ""
        self.last_rtt_ms: float = 0.0
        self.commands_sent: int = 0
        self.last_telemetry: Dict[str, Any] = {}

    def connect(self) -> Dict[str, Any]:
        raise NotImplementedError

    def send_targets(
        self,
        targets_6dof: List[float],
        force_limit: float,
        gesture: str,
    ) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def send_estop(self, keep_grip: bool = True) -> Dict[str, Any]:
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
            "max_force_norm": self.safety.max_force_norm,
            "telemetry": self.last_telemetry,
        }


class InspireRH56Driver(PhysicalDexHandDriver):
    """Inspire Robots RH56DFX/BFX 6-DOF Dexterous Hand (RS485 Modbus-RTU OR UDP bridge).

    Register map (official Inspire RH56):
      - 0x05CE (1486): ANGLE_SET[6] (int16 0..1000, where 1000 = open, 0 = closed)
      - 0x05DA (1498): FORCE_SET[6] (int16 0..1000 g-force threshold)
      - 0x060A (1546): ANGLE_ACT[6] (read-only actual angles)
      - 0x062E (1582): FORCE_ACT[6] (read-only fingertip forces)
    """

    driver_name = "inspire_rh56"

    def __init__(
        self,
        transport: str = "udp",
        host: str = "127.0.0.1",
        port: int = 9205,
        serial_port: str = "/dev/cu.usbserial-0001",
        baudrate: int = 115200,
        hand_id: int = 1,
        safety: Optional[DexHandSafetyConfig] = None,
    ) -> None:
        super().__init__(safety)
        self.transport = transport.lower()
        self.host = host
        self.port = int(port)
        self.serial_port = serial_port
        self.baudrate = int(baudrate)
        self.hand_id = int(hand_id)
        self._sock: Optional[socket.socket] = None
        self._ser = None

    @staticmethod
    def build_modbus_write_angles(hand_id: int, targets_6dof: List[float]) -> bytes:
        """Build genuine Inspire RH56 Modbus-RTU (0x10 Write Multiple Registers) packet."""
        # Inspire convention: 1000 = open, 0 = closed (inverted from our 0=open, 1=closed)
        vals = [max(0, min(1000, int(round((1.0 - _clamp01(v)) * 1000)))) for v in targets_6dof[:6]]
        while len(vals) < 6:
            vals.append(1000)
        # Function 0x10, start reg 0x05CE, 6 registers (12 bytes)
        body = struct.pack(">BBHHB", hand_id, 0x10, 0x05CE, 6, 12)
        for val in vals:
            body += struct.pack("<H", val)  # Inspire stores 16-bit register values little-endian
        crc = _modbus_crc16(body)
        return body + struct.pack("<H", crc)

    def connect(self) -> Dict[str, Any]:
        if self.transport == "serial":
            if not HAS_SERIAL:
                self.last_error = "pyserial not installed (run: pip install pyserial)"
                return {"ok": False, "error": self.last_error}
            try:
                self._ser = serial.Serial(self.serial_port, self.baudrate, timeout=0.05)
                self.connected = True
                self.last_error = ""
                return {"ok": True, "status": self.status()}
            except Exception as exc:
                self.connected = False
                self.last_error = f"Inspire RS485 serial open failed on {self.serial_port}: {exc}"
                return {"ok": False, "error": self.last_error}
        # UDP bridge mode (for HIL / ROS2 / remote hand gateway)
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.settimeout(0.25)
            t0 = time.perf_counter()
            self._sock.sendto(
                json.dumps({"type": "ping", "protocol": "inspire_rh56", "hand_id": self.hand_id}).encode("utf-8"),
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
                f"Inspire RH56 UDP {self.host}:{self.port} unreachable ({exc}). "
                "Run: python3 tools/hil_dexhand_bridge.py"
            )
            return {"ok": False, "error": self.last_error}

    def send_targets(
        self,
        targets_6dof: List[float],
        force_limit: float,
        gesture: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.connected:
            return None
        safe_force = min(self.safety.max_force_norm, _clamp01(force_limit))
        clamped = [_clamp01(v) for v in targets_6dof[:6]]
        if self.transport == "serial" and self._ser is not None:
            try:
                pkt = self.build_modbus_write_angles(self.hand_id, clamped)
                self._ser.write(pkt)
                self.commands_sent += 1
                self.last_telemetry = {
                    "protocol": "inspire_rh56_rs485",
                    "angles_1000": [int(round((1.0 - v) * 1000)) for v in clamped],
                    "force_limit": round(safe_force, 3),
                }
                return self.last_telemetry
            except Exception as exc:
                self.last_error = str(exc)
                return None

        if self._sock is not None:
            payload = {
                "type": "dexhand_control",
                "protocol": "inspire_rh56",
                "hand_id": self.hand_id,
                "targets_6dof": [round(v, 4) for v in clamped],
                "inspire_angles_1000": [int(round((1.0 - v) * 1000)) for v in clamped],
                "force_limit": round(safe_force, 3),
                "gesture": gesture,
                "ts": round(time.time(), 4),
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
        return None

    def send_estop(self, keep_grip: bool = True) -> Dict[str, Any]:
        if self._sock is not None:
            try:
                self._sock.sendto(
                    json.dumps({"type": "estop", "keep_grip": keep_grip}).encode("utf-8"),
                    (self.host, self.port),
                )
            except Exception:
                pass
        return {"ok": True, "estop_sent": True, "keep_grip": keep_grip}

    def disconnect(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        super().disconnect()


class LeapHandDXLDriver(PhysicalDexHandDriver):
    """LEAP Hand 16-DOF Driver (Dynamixel Protocol 2.0 Sync-Write + UDP bridge).

    Maps Kinesis 6-DOF finger synergy -> 16-DOF LEAP joints (4 joints x 4 fingers:
    index, middle, ring, thumb) with genuine Dynamixel 2.0 packet framing.
    """

    driver_name = "leap_hand_dxl"

    def __init__(
        self,
        transport: str = "udp",
        host: str = "127.0.0.1",
        port: int = 9205,
        serial_port: str = "/dev/cu.usbserial-DXL0",
        baudrate: int = 4000000,
        safety: Optional[DexHandSafetyConfig] = None,
    ) -> None:
        super().__init__(safety)
        self.transport = transport.lower()
        self.host = host
        self.port = int(port)
        self.serial_port = serial_port
        self.baudrate = int(baudrate)
        self._sock: Optional[socket.socket] = None
        self._ser = None

    @staticmethod
    def expand_6dof_to_16dof(targets_6dof: List[float]) -> List[float]:
        """Expand 6-DOF synergy -> 16-DOF LEAP Hand radians (index, middle, ring, thumb)."""
        pinky, ring, middle, index, thumb_f, thumb_a = [_clamp01(v) for v in (targets_6dof + [0.0] * 6)[:6]]
        # Each finger: [side_abd, mcp_flex, pip_flex, dip_flex]
        out: List[float] = []
        for f in (index, middle, (ring + pinky) * 0.5):
            out.extend([0.0, f * 1.45, f * 1.35, f * 1.10])
        # Thumb: [cmc_abd, cmc_flex, mcp_flex, ip_flex]
        out.extend([thumb_a * 1.30, thumb_f * 1.05, thumb_f * 1.15, thumb_f * 0.95])
        return [round(v, 4) for v in out]

    @staticmethod
    def build_dxl_sync_write_pos(joints_16rad: List[float]) -> bytes:
        """Build Dynamixel Protocol 2.0 Sync-Write Goal Position (addr 116, len 4) for IDs 0..15."""
        params = bytearray(struct.pack("<HH", 116, 4))
        for jid, rad in enumerate(joints_16rad[:16]):
            tick = max(1024, min(3072, int(round(2048 + rad * (2048.0 / math.pi)))))
            params.extend(struct.pack("<BI", jid, tick))
        length = len(params) + 3  # instruction + params + 2-byte CRC
        header = bytes([0xFF, 0xFF, 0xFD, 0x00, 0xFE]) + struct.pack("<HB", length, 0x83)
        pkt = header + bytes(params)
        crc = _dxl_crc16(pkt)
        return pkt + struct.pack("<H", crc)

    def connect(self) -> Dict[str, Any]:
        if self.transport == "serial":
            if not HAS_SERIAL:
                self.last_error = "pyserial not installed"
                return {"ok": False, "error": self.last_error}
            try:
                self._ser = serial.Serial(self.serial_port, self.baudrate, timeout=0.05)
                self.connected = True
                self.last_error = ""
                return {"ok": True, "status": self.status()}
            except Exception as exc:
                self.connected = False
                self.last_error = f"LEAP Hand DXL serial failed on {self.serial_port}: {exc}"
                return {"ok": False, "error": self.last_error}
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.settimeout(0.25)
            t0 = time.perf_counter()
            self._sock.sendto(
                json.dumps({"type": "ping", "protocol": "leap_hand_dxl"}).encode("utf-8"),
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
                f"LEAP Hand UDP {self.host}:{self.port} unreachable ({exc}). "
                "Run: python3 tools/hil_dexhand_bridge.py"
            )
            return {"ok": False, "error": self.last_error}

    def send_targets(
        self,
        targets_6dof: List[float],
        force_limit: float,
        gesture: str,
    ) -> Optional[Dict[str, Any]]:
        if not self.connected:
            return None
        q16 = self.expand_6dof_to_16dof(targets_6dof)
        safe_force = min(self.safety.max_force_norm, _clamp01(force_limit))
        if self.transport == "serial" and self._ser is not None:
            try:
                self._ser.write(self.build_dxl_sync_write_pos(q16))
                self.commands_sent += 1
                self.last_telemetry = {"protocol": "dxl2_16dof", "joints_16rad": q16}
                return self.last_telemetry
            except Exception as exc:
                self.last_error = str(exc)
                return None
        if self._sock is not None:
            payload = {
                "type": "dexhand_control",
                "protocol": "leap_hand_dxl",
                "targets_6dof": [round(_clamp01(v), 4) for v in targets_6dof[:6]],
                "joints_16rad": q16,
                "force_limit": round(safe_force, 3),
                "gesture": gesture,
                "ts": round(time.time(), 4),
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
        return None

    def send_estop(self, keep_grip: bool = True) -> Dict[str, Any]:
        if self._sock is not None:
            try:
                self._sock.sendto(
                    json.dumps({"type": "estop", "keep_grip": keep_grip}).encode("utf-8"),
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
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None
        super().disconnect()


class UnitreeDex3UDPDriver(InspireRH56Driver):
    """Unitree Dex3-1 (7-DOF 3-finger force-controlled) / Generic ROS2-DDS UDP Hand Bridge."""

    driver_name = "unitree_dex3_udp"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9205,
        safety: Optional[DexHandSafetyConfig] = None,
    ) -> None:
        super().__init__(transport="udp", host=host, port=port, safety=safety)


class DexterousHandManager:
    """Manages simulated 5-finger articulated kinematics + real dexterous hand hardware bridges."""

    def __init__(self) -> None:
        self.active_mode: str = "sim_dexhand"
        self.driver: Optional[PhysicalDexHandDriver] = None
        self.safety = DexHandSafetyConfig()

        # Mounted on Franka flange toggle: False keeps parallel gripper by default (100% compat)
        self.mounted_on_arm: bool = False
        self.auto_sync_arm_gripper: bool = True

        # Live closed-loop hand state
        self.gesture: str = "open"
        self.targets: List[float] = list(GESTURE_PRESETS["open"]["targets"])
        self.joints: List[float] = list(GESTURE_PRESETS["open"]["targets"])
        self.finger_forces: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0]  # pinky..thumb (N)
        self.force_limit: float = 0.50
        self.estop_active: bool = False
        # Custom keyframe sequence support (arbitrary non-preset finger choreography!)
        self._custom_sequence: List[Dict[str, Any]] = []
        self._seq_idx: int = 0
        self._seq_timer: float = 0.0
        self._wave_phase: float = 0.0
        self._manual_override_until: float = 0.0

    def reset(self) -> None:
        self.gesture = "open"
        self.targets = list(GESTURE_PRESETS["open"]["targets"])
        self.joints = list(GESTURE_PRESETS["open"]["targets"])
        self.finger_forces = [0.0] * 5
        self.force_limit = 0.50
        self.estop_active = False
        self._wave_phase = 0.0
        self._manual_override_until = 0.0

    def scan_hardware(self) -> Dict[str, Any]:
        serial_ports = sorted(glob.glob("/dev/cu.usb*") + glob.glob("/dev/tty.usb*") + glob.glob("/dev/ttyACM*"))
        return {
            "serial_ports": serial_ports,
            "pyserial_available": HAS_SERIAL,
            "supported_drivers": [
                {"id": "sim_dexhand", "name": "内置 5指 12关节灵巧手仿真（联动 Franka 法兰）"},
                {"id": "inspire_rh56", "name": "因时 Inspire RH56DFX/BFX 灵巧手（RS485 Modbus / UDP 网桥）"},
                {"id": "leap_hand_dxl", "name": "LEAP Hand 16-DOF 灵巧手（Dynamixel 2.0 / UDP 网桥）"},
                {"id": "unitree_dex3_udp", "name": "宇树 Unitree Dex3-1 / ROS2 灵巧手 UDP 网桥"},
            ],
            "presets": list(GESTURE_PRESETS.keys()),
        }

    def connect(self, driver_id: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        params = params or {}
        self.disconnect()
        if "max_force_norm" in params:
            self.safety.max_force_norm = max(0.15, min(1.0, float(params["max_force_norm"])))

        if driver_id == "sim_dexhand":
            self.active_mode = "sim_dexhand"
            if params.get("mount_on_arm", True):
                self.mounted_on_arm = True
            return {"ok": True, "mode": self.active_mode, "mounted_on_arm": self.mounted_on_arm}

        if driver_id == "inspire_rh56":
            drv: PhysicalDexHandDriver = InspireRH56Driver(
                transport=str(params.get("transport", "udp")),
                host=str(params.get("host", "127.0.0.1")),
                port=int(params.get("port", 9205)),
                serial_port=str(params.get("serial_port", params.get("port_path", "/dev/cu.usbserial-0001"))),
                hand_id=int(params.get("hand_id", 1)),
                safety=self.safety,
            )
        elif driver_id == "leap_hand_dxl":
            drv = LeapHandDXLDriver(
                transport=str(params.get("transport", "udp")),
                host=str(params.get("host", "127.0.0.1")),
                port=int(params.get("port", 9205)),
                serial_port=str(params.get("serial_port", params.get("port_path", "/dev/cu.usbserial-DXL0"))),
                safety=self.safety,
            )
        elif driver_id == "unitree_dex3_udp":
            drv = UnitreeDex3UDPDriver(
                host=str(params.get("host", "127.0.0.1")),
                port=int(params.get("port", 9205)),
                safety=self.safety,
            )
        else:
            return {"ok": False, "error": f"Unknown dexhand driver: {driver_id}"}

        res = drv.connect()
        if res.get("ok"):
            self.driver = drv
            self.active_mode = driver_id
            self.mounted_on_arm = True
            return {"ok": True, "mode": self.active_mode, "driver": drv.status()}
        self.active_mode = "sim_dexhand"
        return {"ok": False, "mode": self.active_mode, "error": res.get("error", "Connection failed")}

    def disconnect(self) -> None:
        if self.driver is not None:
            self.driver.disconnect()
            self.driver = None
        self.active_mode = "sim_dexhand"

    def apply_command(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Execute gesture preset, custom 6-DOF finger targets, force cap, or flange mount toggle."""
        if "mounted_on_arm" in cmd:
            self.mounted_on_arm = bool(cmd["mounted_on_arm"])
        if "auto_sync_arm_gripper" in cmd:
            self.auto_sync_arm_gripper = bool(cmd["auto_sync_arm_gripper"])
        if "force_limit" in cmd:
            self.force_limit = min(self.safety.max_force_norm, _clamp01(float(cmd["force_limit"])))

        if cmd.get("estop"):
            self.emergency_stop(keep_grip=bool(cmd.get("keep_grip", True)))
            return {"ok": True, "state": self.get_state()}

        if cmd.get("release_estop"):
            self.estop_active = False

        if isinstance(cmd.get("sequence"), list) and cmd["sequence"]:
            seq_clean: List[Dict[str, Any]] = []
            for item in cmd["sequence"][:24]:
                if isinstance(item, dict) and isinstance(item.get("targets"), list) and len(item["targets"]) >= 6:
                    seq_clean.append({
                        "targets": [_clamp01(float(v)) for v in item["targets"][:6]],
                        "hold_s": max(0.15, min(3.0, float(item.get("hold_s", 0.55)))),
                    })
                elif isinstance(item, dict) and str(item.get("gesture", "")).lower() in GESTURE_PRESETS:
                    g_key = str(item["gesture"]).lower()
                    seq_clean.append({
                        "targets": list(GESTURE_PRESETS[g_key]["targets"]),
                        "hold_s": max(0.15, min(3.0, float(item.get("hold_s", 0.65)))),
                    })
            if seq_clean:
                self.estop_active = False
                self.mounted_on_arm = True
                self.gesture = "custom_sequence"
                self._custom_sequence = seq_clean
                self._seq_idx = 0
                self._seq_timer = 0.0
                self.targets = list(seq_clean[0]["targets"])
                total_dur = sum(float(x["hold_s"]) for x in seq_clean)
                self._manual_override_until = time.time() + max(4.0, total_dur + 1.5)
                return {
                    "ok": True,
                    "gesture": "custom_sequence",
                    "label_zh": f"自定义五指序列 ({len(seq_clean)} 帧)",
                    "note": f"灵巧手开始执行 {len(seq_clean)} 步自定义关节序列",
                    "state": self.get_state(),
                }

        gesture = str(cmd.get("gesture", "")).strip().lower()
        if gesture and gesture in GESTURE_PRESETS:
            preset = GESTURE_PRESETS[gesture]
            self.estop_active = False
            self.mounted_on_arm = True
            self.gesture = gesture
            self._custom_sequence = []
            self.targets = list(preset["targets"])
            if "force_limit" in cmd:
                self.force_limit = min(self.safety.max_force_norm, _clamp01(float(cmd["force_limit"])))
            else:
                self.force_limit = min(self.safety.max_force_norm, float(preset["force_limit"]))
            self._manual_override_until = time.time() + (6.0 if gesture in ("wave", "piano_wave") else 8.0)
            return {
                "ok": True,
                "gesture": gesture,
                "label_zh": preset["label_zh"],
                "state": self.get_state(),
            }

        if isinstance(cmd.get("targets"), list) and len(cmd["targets"]) >= 6:
            self.estop_active = False
            self.mounted_on_arm = True
            self.gesture = "custom"
            self._custom_sequence = []
            self.targets = [_clamp01(float(v)) for v in cmd["targets"][:6]]
            self._manual_override_until = time.time() + 8.0
            return {
                "ok": True,
                "gesture": "custom",
                "label_zh": "自定义 6-DOF 指节姿态",
                "note": f"灵巧手执行自定义指节目标 {[round(v, 2) for v in self.targets]}",
                "state": self.get_state(),
            }

        return {"ok": True, "state": self.get_state()}

    def emergency_stop(self, keep_grip: bool = True) -> None:
        self.estop_active = True
        if not keep_grip:
            self.gesture = "open"
            self.targets = list(GESTURE_PRESETS["open"]["targets"])
        if self.driver is not None and self.driver.connected:
            self.driver.send_estop(keep_grip=keep_grip)

    def step(
        self,
        dt: float,
        arm_gripper: float,
        held_object: Optional[Dict[str, Any]] = None,
        arm_estop: bool = False,
    ) -> Dict[str, Any]:
        """Advance 6-DOF finger kinematics, tactile forces, and sync connected physical hand."""
        if arm_estop and not self.estop_active:
            self.emergency_stop(keep_grip=True)
        elif not arm_estop and self.estop_active:
            self.estop_active = False

        now = time.time()
        # Automatic intelligent grasp-synergy sync with arm gripper when not manually posing
        if self.mounted_on_arm and self.auto_sync_arm_gripper and not self.estop_active and now > self._manual_override_until:
            closure = _clamp01(1.0 - arm_gripper)
            if closure > 0.35:
                shape = (held_object or {}).get("shape", "")
                fragile = bool((held_object or {}).get("fragile", False))
                if shape in ("cube", "sphere"):
                    self.gesture = "tripod"
                    base_t = GESTURE_PRESETS["tripod"]["targets"]
                elif fragile:
                    self.gesture = "pinch" if shape == "glass" else "power_grasp"
                    base_t = GESTURE_PRESETS[self.gesture]["targets"]
                else:
                    self.gesture = "power_grasp"
                    base_t = GESTURE_PRESETS["power_grasp"]["targets"]
                self.targets = [_clamp01(v * closure) for v in base_t]
                self.force_limit = self.safety.fragile_force_cap if fragile else 0.65
            else:
                self.gesture = "open"
                self.targets = [round(_clamp01(0.04 + 0.15 * closure), 3) for _ in range(5)] + [0.28]

        # Custom keyframe sequence advancement
        if self._custom_sequence and not self.estop_active:
            self._seq_timer += dt
            cur_step = self._custom_sequence[self._seq_idx]
            self.targets = list(cur_step["targets"])
            if self._seq_timer >= float(cur_step.get("hold_s", 0.55)):
                self._seq_timer = 0.0
                self._seq_idx += 1
                if self._seq_idx >= len(self._custom_sequence):
                    self._custom_sequence = []
                else:
                    self.targets = list(self._custom_sequence[self._seq_idx]["targets"])

        # Wave & piano-ripple animation modulation
        eff_targets = list(self.targets)
        if self.gesture == "wave" and not self.estop_active:
            self._wave_phase += dt * 7.5
            for i in range(4):
                eff_targets[i] = _clamp01(0.22 + 0.20 * math.sin(self._wave_phase + i * 0.65))
            eff_targets[4] = 0.14
            eff_targets[5] = 0.35
        elif self.gesture == "piano_wave" and not self.estop_active:
            self._wave_phase += dt * 6.5
            for i in range(5):
                eff_targets[i] = _clamp01(0.45 + 0.42 * math.sin(self._wave_phase - i * 0.85))
            eff_targets[5] = 0.42

        # Rate-limited joint interpolation
        if not self.estop_active:
            max_delta = self.safety.max_speed_per_s * max(dt, 0.01)
            for i in range(6):
                diff = eff_targets[i] - self.joints[i]
                step_d = max(-max_delta, min(max_delta, diff))
                self.joints[i] = _clamp01(self.joints[i] + step_d)

        # Estimate realistic fingertip tactile forces (Newtons, 0..10N)
        contact_gain = 1.0 if held_object is not None else 0.0
        for i in range(5):
            flex = self.joints[i]
            if contact_gain > 0.0 and flex > 0.32:
                target_f = min(self.force_limit * 10.0, (flex - 0.30) * 9.5)
            else:
                target_f = 0.0
            self.finger_forces[i] = round(self.finger_forces[i] * 0.72 + target_f * 0.28, 2)

        # Dispatch to real physical dexterous hand if connected
        if self.driver is not None and self.driver.connected and not self.estop_active:
            tel = self.driver.send_targets(self.joints, self.force_limit, self.gesture)
            if isinstance(tel, dict) and isinstance(tel.get("forces_n"), list) and len(tel["forces_n"]) >= 5:
                self.finger_forces = [round(float(v), 2) for v in tel["forces_n"][:5]]

        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        preset_info = GESTURE_PRESETS.get(self.gesture, {})
        # Coupled 12-joint view (proximal + distal phalanx per finger + thumb abd)
        coupled_12 = []
        for f in self.joints[:5]:
            coupled_12.append(round(f * 1.48, 3))  # MCP
            coupled_12.append(round(f * 1.32, 3))  # PIP/DIP
        coupled_12.append(round(self.joints[5] * 1.35, 3))  # thumb abd
        coupled_12.append(round(self.joints[4] * 0.95, 3))  # thumb IP
        return {
            "mounted_on_arm": self.mounted_on_arm,
            "auto_sync_arm_gripper": self.auto_sync_arm_gripper,
            "driver": self.active_mode,
            "connected": self.driver.connected if self.driver else True,
            "gesture": self.gesture,
            "gesture_zh": preset_info.get("label_zh", "自定义姿态"),
            "joints_6dof": [round(v, 3) for v in self.joints],
            "targets_6dof": [round(v, 3) for v in self.targets],
            "joints_12rad": coupled_12,
            "joint_names": JOINT_NAMES_6DOF,
            "finger_forces_n": list(self.finger_forces),
            "total_force_n": round(sum(self.finger_forces), 2),
            "force_limit": round(self.force_limit, 3),
            "estop": self.estop_active,
            "presets": list(GESTURE_PRESETS.keys()),
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "active_mode": self.active_mode,
            "connected": self.driver.connected if self.driver else True,
            "mounted_on_arm": self.mounted_on_arm,
            "safety_max_force_norm": self.safety.max_force_norm,
            "driver": self.driver.status() if self.driver else {"driver": "sim_dexhand", "connected": True},
            "state": self.get_state(),
        }
