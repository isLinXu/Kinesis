"""Standalone localhost Franka UDP regression without model dependencies."""

import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def assert_true(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"  [PASS] {message}")


async def test_franka_udp_hil() -> None:

    import socket, threading
    from tools.hil_robot_bridge import FrankaHILController
    from rua.real_robots import HardwareRobotManager
    from rua.embodiment import ActionCommand

    # Start in-process UDP HIL Franka bridge on an ephemeral port
    ctrl = FrankaHILController()
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp_sock.bind(("127.0.0.1", 0))
    hil_port = udp_sock.getsockname()[1]
    stop_flag = threading.Event()

    def serve_udp() -> None:
        udp_sock.settimeout(0.1)
        while not stop_flag.is_set():
            try:
                data, addr = udp_sock.recvfrom(4096)
                resp = ctrl.handle_packet(json.loads(data.decode("utf-8")))
                udp_sock.sendto(json.dumps(resp).encode("utf-8"), addr)
            except socket.timeout:
                continue
            except OSError:
                break

    th = threading.Thread(target=serve_udp, daemon=True)
    th.start()
    hw = HardwareRobotManager()
    try:
        conn = hw.connect("franka_udp_bridge", {"host": "127.0.0.1", "port": hil_port, "max_speed_mps": 0.15})
        if not conn["ok"]:
            raise AssertionError(conn["error"])
        assert_true(hw.driver.connected, f"Franka UDP HIL bridge connected (RTT {hw.driver.last_rtt_ms:.2f} ms)")
        tel = hw.dispatch_step(ActionCommand(dx=0.05, dy=0.0, dz=0.0, source="jepa_mpc"), [0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.78], 0.8, dt=0.04)
        assert_true(tel is not None and tel.get("packets", 0) >= 2,
                    f"Control response received (packets={(tel or {}).get('packets')}, error={hw.driver.last_error!r})")
        assert_true(tel["seq"] == 1 and hw.driver.status()["feedback"]["consecutive_misses"] == 0,
                    "HIL state matches the control sequence")
        # Verify safety speed clamp limited dx=0.05 -> <= 0.006m at 0.15m/s * 0.04s!
        assert_true(0 < ctrl.ee_pos[0] <= 0.006001, f"Simulated velocity clamp enforced (actual dx={ctrl.ee_pos[0]:.4f}m <= 0.006m)")
        hw.emergency_stop()
        await asyncio.sleep(0.05)
        assert_true(ctrl.estop is True, "Local HIL controller received stop")
    finally:
        hw.disconnect()
        stop_flag.set()
        udp_sock.close()


if __name__ == "__main__":
    asyncio.run(test_franka_udp_hil())
