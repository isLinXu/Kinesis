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
import math
import socket
import uuid
import time


class FrankaHILController:
    def __init__(self) -> None:
        self.q = [0.0, -0.35, 0.0, -2.52, 0.0, 2.16, 0.785]
        self.ee_pos = [0.0, -0.02, 0.30]
        self.gripper = 1.0
        self.estop = False
        self.packets = 0
        self.last_control = None
        self.last_seq = 0
        self.session = uuid.uuid4().hex
        self.stop_reason = ""

    def stop(self, reason: str) -> None:
        # HIL only. A physical adapter needs an independent actuator stop here.
        self.estop = True
        self.stop_reason = self.stop_reason or reason

    def check_watchdog(self) -> bool:
        if self.last_control is not None and time.monotonic() - self.last_control >= 0.25:
            self.stop("control_timeout")
        return self.estop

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
        self.check_watchdog()
        if mtype == "ping":
            return {
                "type": "pong",
                "peer_kind": "hil",
                "supports_seq": True,
                "session": self.session,
                "frame": "kinesis_table_m",
                "gripper": self.gripper,
                "stop_reason": self.stop_reason,
                "robot": "Franka-FR3-HIL-Bridge",
                "q": [round(v, 4) for v in self.q],
                "ee_pos": [round(v, 4) for v in self.ee_pos],
                "estop": self.estop,
            }
        if mtype == "estop":
            self.stop("remote_stop")
            return {"type": "estop_ack", "estop": True, "ts": round(time.time(), 3)}
        if mtype == "control":
            seq = msg.get("seq")
            if msg.get("source") == "estop":
                self.stop("remote_stop")
            if self.estop:
                return {"type": "state", "seq": seq, "estop": True, "reason": self.stop_reason}
            if type(seq) is not int or seq <= self.last_seq:
                return {"type": "error", "error": "missing or stale sequence"}
            if msg.get("session") != self.session:
                return {"type": "error", "error": "wrong bridge session"}
            for field, size in (("ee_delta", 3), ("target_q", 7)):
                values = msg.get(field)
                if not isinstance(values, list) or len(values) != size or not all(
                    type(x) in (float, int) and math.isfinite(x) for x in values
                ):
                    self.stop("invalid_control")
                    return {"type": "error", "estop": True, "reason": self.stop_reason}
            grip = msg.get("gripper")
            if type(grip) not in (float, int) or not 0 <= grip <= 1:
                self.stop("invalid_gripper")
                return {"type": "error", "estop": True, "reason": self.stop_reason}
            self.last_seq = seq
            self.last_control = time.monotonic()
            if msg.get("source") != "feedback_probe":
                self._apply_to_hardware(msg["ee_delta"], msg["target_q"], grip)
            return {
                "type": "state",
                "seq": msg.get("seq"),
                "session": self.session,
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
    sock.settimeout(0.025)
    print(f"[Franka-Bridge] Listening on udp://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        while True:
            try:
                data, addr = sock.recvfrom(4096)
            except socket.timeout:
                ctrl.check_watchdog()
                continue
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
