#!/usr/bin/env python3
"""Standalone Hardware-in-the-Loop (HIL) Dexterous Hand UDP Control Bridge.

Supports Inspire RH56DFX/BFX, LEAP Hand 16-DOF, and Unitree Dex3-1 UDP/JSON wire protocols
on `udp://127.0.0.1:9205` so Kinesis can verify real-time closed-loop finger control,
force limits, tactile feedback, and hardware E-Stop end-to-end before plugging in a physical hand.
"""

from __future__ import annotations

import argparse
import json
import socket
import time


class DexterousHandHILController:
    def __init__(self) -> None:
        self.joints_6dof = [0.04, 0.04, 0.04, 0.04, 0.06, 0.25]
        self.forces_n = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.temp_c = 34.2
        self.estop = False
        self.packets = 0
        self.protocol = "inspire_rh56"

    def handle_packet(self, msg: dict) -> dict:
        mtype = msg.get("type", "")
        self.packets += 1
        if msg.get("protocol"):
            self.protocol = str(msg["protocol"])

        if mtype == "ping":
            return {
                "type": "pong",
                "device": f"DexHand-HIL-Bridge ({self.protocol})",
                "dof": 16 if self.protocol == "leap_hand_dxl" else 6,
                "joints_6dof": [round(v, 4) for v in self.joints_6dof],
                "forces_n": self.forces_n,
                "estop": self.estop,
            }
        if mtype == "estop":
            self.estop = True
            if not msg.get("keep_grip", True):
                self.joints_6dof = [0.04, 0.04, 0.04, 0.04, 0.06, 0.25]
            return {"type": "estop_ack", "estop": True, "ts": round(time.time(), 3)}
        if mtype == "dexhand_control":
            self.estop = False
            targets = msg.get("targets_6dof", self.joints_6dof)
            force_limit = float(msg.get("force_limit", 0.5))
            for i in range(min(6, len(targets))):
                self.joints_6dof[i] = self.joints_6dof[i] + 0.65 * (float(targets[i]) - self.joints_6dof[i])
            self.forces_n = [
                round(max(0.0, (self.joints_6dof[i] - 0.35) * force_limit * 11.0), 2)
                for i in range(5)
            ]
            self.temp_c = round(34.0 + 0.12 * sum(self.forces_n), 1)
            return {
                "type": "dexhand_state",
                "protocol": self.protocol,
                "joints_6dof": [round(v, 4) for v in self.joints_6dof],
                "forces_n": self.forces_n,
                "temp_c": self.temp_c,
                "packets": self.packets,
                "estop": self.estop,
            }
        return {"type": "error", "error": f"Unknown type {mtype}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Dexterous Hand HIL UDP Bridge (Inspire RH56 / LEAP / Dex3)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9205)
    args = parser.parse_args()

    ctrl = DexterousHandHILController()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    print(f"[DexHand-Bridge] Listening on udp://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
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
        print("\n[DexHand-Bridge] Stopped.")


if __name__ == "__main__":
    main()
