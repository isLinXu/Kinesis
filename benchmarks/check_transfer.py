"""Loopback-only UDP + encoded marker frames. No external endpoint or physical actuator."""
import asyncio
import json
from pathlib import Path
import socket
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_phase4 import PROGRAM, fixture
from rua.config import RUAConfig
from rua.runtime import RUARuntime
from rua.transfer import assessment
from rua.mission import goals_for
from rua.ws_server import RUAWebServer
from tools.hil_robot_bridge import FrankaHILController
from unittest.mock import AsyncMock


async def main():
    rt = RUARuntime(RUAConfig())
    api = RUAWebServer(rt)
    api._send_http = AsyncMock()
    jpeg = fixture()
    ctrl = FrankaHILController()
    stop = threading.Event()
    seen = []
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(.02)

        def serve():
            while not stop.is_set():
                try:
                    raw, addr = sock.recvfrom(4096)
                except socket.timeout:
                    ctrl.check_watchdog()
                    continue
                msg = json.loads(raw)
                seen.append(msg)
                sock.sendto(json.dumps(ctrl.handle_packet(msg)).encode(), addr)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        rt._running = True  # step explicitly so the first probe and the fault are observable
        try:
            rt.mission.start(rt, PROGRAM)
            result = await rt.connect_arm("franka_udp_bridge", dict(host="127.0.0.1", port=sock.getsockname()[1]))
            assert result["ok"], result
            rt.step_once()
            assert not ctrl.last_control and not rt.agent.has_suspended()
            assert rt.mission.status == "cancelled"
            assert rt.agent.resume_suspended()[0] and not rt.agent.is_busy()
            rt.cameras.slots["exo"] = dict(mode="opencv", source="synthetic")
            rt.table_vision.enabled = True
            for _ in range(3):
                rt.step_once()
                await rt.read_table(jpeg, time.monotonic(), "opencv")
            state = assessment(rt, rt.world_snapshot(), goals_for(PROGRAM, rt.env))
            assert state["peer"] == "hil" and state["arm"] == "franka_feedback", state
            assert state["table"]["fresh"] and len(state["table"]["objects"]) == 5, state
            assert "nonphysical_or_unknown_peer" in state["blockers"] and not state["motion_authorized"]
            await api._handle_api(None, "POST", "/v1/transfer/guard", b'{"enable":true}')
            assert api._send_http.await_args.args[1] == 200, api._send_http.await_args
            controls = [p for p in seen if p["type"] == "control"]
            assert controls[0]["source"] == "feedback_probe"
            assert all(p["ee_delta"] == [0., 0., 0.] for p in controls)
            await rt.read_table(fixture(skip=(4,)), time.monotonic(), "opencv")
            rt.step_once()
            for _ in range(20):
                if ctrl.estop:
                    break
                await asyncio.sleep(.005)
            assert ctrl.estop and rt.hardware.fault == "visual_reference_lost"
            assert not rt.agent.resume_suspended()[0]
            assert len(controls) == sum(p["type"] == "control" for p in seen)
            print(json.dumps(dict(peer=state["peer"], source="synthetic_jpeg", controls=len(controls),
                                  inherited_tasks=False, stable_markers=len(state["table"]["objects"]),
                                  fault=rt.hardware.fault, stop_confirmed=ctrl.estop, motion_authorized=False)))
        finally:
            await rt.stop()
            stop.set()
            thread.join(timeout=1)


if __name__ == "__main__":
    asyncio.run(main())
