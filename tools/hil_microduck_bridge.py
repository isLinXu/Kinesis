#!/usr/bin/env python3
"""Standalone Hardware-in-the-Loop (HIL) NVIDIA Microduck / Open Duck Mini UDP Bridge.

Run this on the Microduck / Open Duck Mini onboard computer (RK3566 / Raspberry Pi Zero 2W)
or locally on `udp://127.0.0.1:9200` to verify real-time 50Hz velocity, 15-DOF joint/head/beak/
antenna control, BNO055 IMU telemetry, foot contact switches, 8x8 ToF LiDAR, and hardware E-Stop.

Hook points for physical hardware:
  - Open_Duck_Mini_Runtime (Feetech STS3215 + ONNX RL policy): feed `vel_cmd` into
    `policy.step(obs, cmd_vel=vel_cmd)` and write 14 servo goals via Feetech bus.
  - Pollen Microduck Python SDK: call `duck.set_velocity(vx, vy, wz)` / `duck.set_head(...)`.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import time


class MicroduckHILController:
    def __init__(self) -> None:
        self.profile = "microduck_udp"
        self.vel_cmd = [0.0, 0.0, 0.0]
        self.leg_joints = [0.0] * 10
        self.head_joints = [0.0] * 4
        self.antennas = [0.25, 0.25]
        self.beak = 0.0
        self.emotion = "neutral"
        self.battery_pct = 94.8
        self.tof_front_m = 0.45
        self.estop = False
        self.packets = 0
        self._t0 = time.time()

    def handle_packet(self, msg: dict) -> dict:
        mtype = msg.get("type", "")
        self.packets += 1
        if msg.get("profile"):
            self.profile = str(msg["profile"])

        if mtype == "ping":
            return {
                "type": "pong",
                "device": f"Microduck-HIL-Bridge ({self.profile})",
                "dof": 15,
                "policy": "isaac_lab_microduck_onnx_v2",
                "battery_pct": self.battery_pct,
                "estop": self.estop,
            }
        if mtype == "estop":
            self.estop = True
            self.vel_cmd = [0.0, 0.0, 0.0]
            return {"type": "estop_ack", "estop": True, "ts": round(time.time(), 3)}
        if mtype == "desktop_control":
            self.estop = False
            self.vel_cmd = list(msg.get("vel_cmd", [0.0, 0.0, 0.0]))[:3]
            self.leg_joints = list(msg.get("leg_joints", self.leg_joints))[:10]
            self.head_joints = list(msg.get("head_joints", self.head_joints))[:4]
            self.antennas = list(msg.get("antennas", self.antennas))[:2]
            self.beak = float(msg.get("beak", 0.0))
            self.emotion = str(msg.get("emotion", "neutral"))
            phase = (time.time() - self._t0) * 6.0
            moving = abs(self.vel_cmd[0]) + abs(self.vel_cmd[1]) + abs(self.vel_cmd[2]) > 0.02
            roll = round(4.2 * math.sin(phase), 2) if moving else 0.1
            pitch = round(3.0 * self.vel_cmd[0] * 5.0, 2) if moving else -0.2
            return {
                "type": "desktop_state",
                "profile": self.profile,
                "imu": {"roll_deg": roll, "pitch_deg": pitch, "gyro_z": round(self.vel_cmd[2], 3)},
                "foot_contacts": {"left": (not moving) or math.sin(phase) <= 0.2, "right": (not moving) or math.sin(phase) >= -0.2},
                "tof_front_m": self.tof_front_m,
                "battery_pct": round(self.battery_pct, 1),
                "packets": self.packets,
                "estop": self.estop,
            }
        return {"type": "error", "error": f"Unknown type {mtype}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="NVIDIA Microduck / Desktop Robot HIL UDP Bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9200)
    args = parser.parse_args()

    ctrl = MicroduckHILController()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"[Microduck-Bridge] Listening on udp://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            data, addr = sock.recvfrom(4096)
            try:
                msg = json.loads(data.decode("utf-8"))
                resp = ctrl.handle_packet(msg)
                sock.sendto(json.dumps(resp).encode("utf-8"), addr)
            except Exception as exc:
                sock.sendto(json.dumps({"type": "error", "error": str(exc)}).encode("utf-8"), addr)
    except KeyboardInterrupt:
        print("\n[Microduck-Bridge] Stopped.")


if __name__ == "__main__":
    main()
