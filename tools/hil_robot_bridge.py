#!/usr/bin/env python3
"""Standalone Franka Emika Panda / FR3 Hardware-in-the-Loop (HIL) UDP Robot Bridge.

Run this script on your Franka control PC (or locally on 127.0.0.1:9100 to verify the exact
real-time wire protocol end-to-end before plugging in a physical robot).

To bind to a physical Franka Panda / FR3 via `franky` or `franka_ros2`:
  - Replace the `_apply_to_hardware` method with `robot.move(CartesianVelocityMotion(...))`
    or publish `/servo_node/delta_twist_cmds`.
"""

from __future__ import annotations

import argparse
import json
import socket
import time


class FrankaHILController:
    def __init__(self) -> None:
        self.q = [0.0, -0.35, 0.0, -2.52, 0.0, 2.16, 0.785]
        self.ee_pos = [0.0, -0.02, 0.30]
        self.gripper = 1.0
        self.estop = False
        self.packets = 0

    def _apply_to_hardware(self, ee_delta, target_q, gripper) -> None:
        # Hook point for real `franky` / `polymetis` / `franka_ros2` execution:
        #   robot.set_cartesian_velocity(ee_delta / dt)
        #   gripper_ctrl.move(width=gripper * 0.08, speed=0.1)
        if not self.estop:
            for i in range(min(3, len(ee_delta))):
                self.ee_pos[i] += float(ee_delta[i])
            if len(target_q) >= 7:
                self.q = [self.q[i] + 0.55 * (float(target_q[i]) - self.q[i]) for i in range(7)]
            self.gripper = float(gripper)

    def handle_packet(self, msg: dict) -> dict:
        mtype = msg.get("type", "")
        self.packets += 1
        if mtype == "ping":
            return {
                "type": "pong",
                "robot": "Franka-FR3-HIL-Bridge",
                "q": [round(v, 4) for v in self.q],
                "ee_pos": [round(v, 4) for v in self.ee_pos],
                "estop": self.estop,
            }
        if mtype == "estop":
            self.estop = True
            return {"type": "estop_ack", "estop": True, "ts": round(time.time(), 3)}
        if mtype == "control":
            if msg.get("source") != "estop":
                self.estop = False
            self._apply_to_hardware(
                msg.get("ee_delta", [0, 0, 0]),
                msg.get("target_q", self.q),
                msg.get("gripper", self.gripper),
            )
            return {
                "type": "state",
                "q": [round(v, 4) for v in self.q],
                "ee_pos": [round(v, 4) for v in self.ee_pos],
                "gripper": round(self.gripper, 3),
                "packets": self.packets,
                "estop": self.estop,
            }
        return {"type": "error", "error": f"Unknown type {mtype}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Franka Panda / FR3 UDP Real-Time Control Bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    args = parser.parse_args()

    ctrl = FrankaHILController()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"[Franka-Bridge] Listening on udp://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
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
        print("\n[Franka-Bridge] Stopped.")


if __name__ == "__main__":
    main()
