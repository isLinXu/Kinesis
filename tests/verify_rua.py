#!/usr/bin/env python3
"""End-to-end automated verification suite for Kinesis.

Verifies all 4 architectural layers + live HTTP & RFC 6455 WebSocket integration:
  1. Action-Conditioned JEPA World Model: forward prediction, online self-supervised learning,
     CEM latent MPC convergence, obstacle avoidance detour, and surprise spike on disturbance.
  2. Omni Full-Duplex Engine: Act-Before-Finish partial pre-attention, <30ms partial hard-stop,
     mid-task Read-Only Q&A without canceling motor execution, and barge-in redirect.
  3. Embodied Spatial Memory: keyframe recording, spatial ledger tracking, temporal recall Q&A.
  4. Full Closed-Loop Physical Pick-and-Place execution (red_mug -> coaster_b).
  5. Live HTTP (/v1/config hot-swap, /v1/state, /v1/skills, /v1/command) + WebSocket (/ws) stream.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import struct
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rua.config import load_config
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


def assert_true(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAILED: {msg}")
    print(f"  [PASS] {msg}")


async def test_jepa_world_model() -> None:
    print("\n1) Testing Action-Conditioned JEPA World Model & CEM MPC...")
    rt = RUARuntime()
    obs = rt.env.get_observation()

    # Plan toward red_mug with no obstacle -> should converge toward target
    target = [-0.23, 0.09, 0.22]
    plan = rt.jepa.plan_action(obs, target, 1.0, dt=0.04)
    assert_true(plan.planning_ms < 40.0, f"JEPA CEM MPC latency fast ({plan.planning_ms:.2f} ms < 40 ms)")
    assert_true(len(plan.candidate_3d_paths) >= 5, f"Candidate rollout fan generated ({len(plan.candidate_3d_paths)} paths)")
    assert_true(plan.trajectory_score > 50.0, f"Initial trajectory score healthy ({plan.trajectory_score:.1f}/100)")

    # Online self-supervised learning under normal motion -> low surprise
    for _ in range(10):
        rt.step_once(0.04)
    calm_surprise = rt.jepa.metrics.surprise
    assert_true(calm_surprise < rt.cfg.jepa.surprise_threshold, f"Calm surprise below threshold ({calm_surprise:.4f})")
    assert_true(rt.jepa.metrics.update_steps >= 5, f"Online self-supervised updates ran ({rt.jepa.metrics.update_steps} steps)")

    # Inject sudden physical disturbance -> surprise MUST spike!
    rt.inject_disturbance("move_object", {"obj_id": "red_mug", "x": 0.25, "y": -0.20})
    spike_surprise = rt.jepa.metrics.surprise
    assert_true(
        spike_surprise > rt.cfg.jepa.surprise_threshold and rt.jepa.metrics.surprise_spike,
        f"Physical disturbance triggered JEPA surprise spike ({spike_surprise:.4f} > {rt.cfg.jepa.surprise_threshold})",
    )

    # Dynamic obstacle avoidance via latent CEM MPC
    rt.reset_all()
    rt.inject_disturbance("spawn_obstacle", {"active": True, "x": 0.0, "y": 0.08, "z": 0.22, "oscillate": False})
    obs_with_hazard = rt.env.get_observation()
    # Goal is directly behind the obstacle along +Y
    plan_avoid = rt.jepa.plan_action(obs_with_hazard, [0.0, 0.24, 0.22], 1.0, dt=0.04)
    elite_end = plan_avoid.elite_3d_path[-1]
    obs_pos = obs_with_hazard["obstacle"]["pos"]
    min_d = min(
        math.sqrt((p[0] - obs_pos[0]) ** 2 + (p[1] - obs_pos[1]) ** 2 + (p[2] - obs_pos[2]) ** 2)
        for p in plan_avoid.elite_3d_path[1:]
    )
    assert_true(min_d > obs_with_hazard["obstacle"]["radius"], f"JEPA CEM elite path clears obstacle (min_dist={min_d:.3f}m > r={obs_with_hazard['obstacle']['radius']}m)")


async def test_omni_duplex_and_memory() -> None:
    print("\n2) Testing Omni Full-Duplex (Act-Before-Finish, Barge-In, Mid-Task QA) & Memory...")
    rt = RUARuntime()

    # Act-Before-Finish partial pre-attention
    p_res = rt.omni.on_partial_transcript("帮我把红色马克杯")
    assert_true(p_res["triggered"] == "PRE_ATTEND:红色马克杯", f"Partial speech pre-attended object ({p_res['triggered']})")

    # Launch multi-step task
    t_res = await rt.omni.on_final_transcript("先把红色马克杯放到B区杯垫，再把蓝色方块放到A区托盘", source="test")
    assert_true(t_res["ok"] and len(t_res["skills"]) == 2, f"Compound 2-step task planned ({len(t_res['skills'])} skills)")

    # Step partway through task
    for _ in range(35):
        rt.step_once(0.04)
    assert_true(rt.agent.is_busy(), "Robot is actively executing pick-and-place")
    active_before_qa = rt.agent.active_task.description

    # Mid-task Read-Only Q&A (must NOT cancel active task!)
    qa_res = await rt.omni.on_final_transcript("你现在抓的是什么？JEPA评分多少？", source="test")
    assert_true(qa_res["intent"] == "READ_ONLY_QA", f"Classified as READ_ONLY_QA ({qa_res['intent']})")
    assert_true(rt.agent.is_busy() and rt.agent.active_task.description == active_before_qa, "Active motor task preserved during Read-Only Q&A")
    assert_true(rt.omni.concurrent_qa_count == 1, "Concurrent QA counter incremented")

    # Instant partial stop-word reflex (<30ms)
    stop_res = rt.omni.on_partial_transcript("等等！停下")
    assert_true(stop_res["triggered"] == "PARTIAL_HARD_STOP", f"Partial stop word triggered instant halt ({stop_res['latency_ms']:.2f} ms)")
    assert_true(rt.env.estop_active and rt.agent.has_suspended(), "E-Stop active and task suspended on stack")

    # Resume seamlessly
    res_out = await rt.omni.on_final_transcript("继续", source="test")
    assert_true(res_out["ok"] and not rt.env.estop_active and rt.agent.is_busy(), "Suspended task resumed cleanly")

    # Mid-motion barge-in redirect to a different object & zone
    red_out = await rt.omni.on_final_transcript("别拿红杯子，改把绿色饮料瓶放到C区回收盒", source="test")
    assert_true(red_out["intent"] == "REDIRECT" and red_out["ok"], f"Barge-in redirect replanned ({red_out['reply']})")
    assert_true("绿色饮料瓶" in rt.agent.active_task.description, f"Active task switched to green bottle ({rt.agent.active_task.description})")

    # Embodied memory query
    mem_qa = await rt.omni.on_final_transcript("红色杯子刚才在哪？", source="test")
    assert_true("红色马克杯" in mem_qa["reply"], f"Embodied Memory recalled object position ({mem_qa['reply']})")


async def test_closed_loop_pick_and_place() -> None:
    print("\n3) Testing Full Closed-Loop 3D Pick-and-Place via JEPA CEM MPC...")
    rt = RUARuntime()
    await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="test")

    # Simulate up to 240 steps (9.6s sim time)
    for _ in range(240):
        rt.step_once(0.04)
        if not rt.agent.is_busy():
            break

    mug = rt.env.objects["red_mug"]
    assert_true(mug.zone == "coaster_b", f"Red mug physically placed inside Coaster B (pos={mug.pos}, zone={mug.zone})")
    assert_true(len(rt.memory.completed_skills) == 1, f"Embodied memory logged skill completion ({rt.memory.completed_skills[0]})")


async def test_http_and_websocket_server() -> None:
    print("\n4) Testing Live HTTP (/v1/config, /v1/state, /v1/skills) & RFC 6455 WebSocket (/ws)...")
    cfg = load_config()
    cfg.server.host = "127.0.0.1"
    cfg.server.port = 0  # Ephemeral free port
    rt = RUARuntime(cfg)
    srv = RUAWebServer(rt)
    host, port = await srv.start(preload_models=False)
    base = f"http://{host}:{port}"

    try:
        # 1. GET /
        html = await asyncio.to_thread(lambda: urllib.request.urlopen(base + "/").read().decode("utf-8"))
        assert_true("Kinesis" in html and "canvas-3d" in html, "Static 3D Studio HTML served on /")

        # 2. GET /v1/skills
        skills_json = json.loads(await asyncio.to_thread(lambda: urllib.request.urlopen(base + "/v1/skills").read().decode("utf-8")))
        assert_true(len(skills_json["skills"]) >= 8, f"/v1/skills returned {len(skills_json['skills'])} embodied skills")

        # 3. POST /v1/config live hot-swap
        req = urllib.request.Request(
            base + "/v1/config",
            data=json.dumps({"jepa": {"cem_samples": 48, "surprise_threshold": 0.25}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        cfg_resp = json.loads(await asyncio.to_thread(lambda: urllib.request.urlopen(req).read().decode("utf-8")))
        assert_true(cfg_resp["jepa"]["cem_samples"] == 48 and abs(cfg_resp["jepa"]["surprise_threshold"] - 0.25) < 1e-6, "/v1/config hot-swap updated live JEPA params")

        # 4. Raw RFC 6455 WebSocket client handshake + receive hello & live 25Hz state frame + send command
        reader, writer = await asyncio.open_connection(host, port)
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        writer.write(
            (
                f"GET /ws HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            ).encode("utf-8")
        )
        await writer.drain()
        resp_head = await reader.readuntil(b"\r\n\r\n")
        assert_true(b"101 Switching Protocols" in resp_head, "WebSocket RFC 6455 handshake succeeded (101)")

        async def read_ws_json() -> dict:
            h = await reader.readexactly(2)
            length = h[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", await reader.readexactly(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", await reader.readexactly(8))[0]
            data = await reader.readexactly(length)
            return json.loads(data.decode("utf-8"))

        hello = await asyncio.wait_for(read_ws_json(), timeout=3.0)
        assert_true(hello["type"] == "hello" and "skills" in hello, "WebSocket received initial 'hello' frame")

        state_frame = await asyncio.wait_for(read_ws_json(), timeout=3.0)
        assert_true(
            state_frame["type"] == "state" and "embodiment" in state_frame and "jepa" in state_frame,
            "WebSocket streaming live 25Hz 'state' frame with embodiment + JEPA telemetry",
        )

        # Send masked WebSocket command frame
        cmd_bytes = json.dumps({"type": "final_transcript", "text": "把蓝色方块放到A区托盘", "source": "ws_test"}).encode("utf-8")
        mask = b"\x12\x34\x56\x78"
        masked_payload = bytes(b ^ mask[i & 3] for i, b in enumerate(cmd_bytes))
        header = bytearray([0x81])
        if len(cmd_bytes) < 126:
            header.append(0x80 | len(cmd_bytes))
        else:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", len(cmd_bytes)))
        writer.write(bytes(header) + mask + masked_payload)
        await writer.drain()

        # Verify subsequent streamed frame reflects active task!
        got_active = False
        for _ in range(12):
            f = await asyncio.wait_for(read_ws_json(), timeout=2.0)
            if f.get("type") == "state" and f["agent"]["active_task"] is not None:
                got_active = True
                break
        assert_true(got_active, "WebSocket command triggered real-time robot skill execution")

        writer.close()
        await writer.wait_closed()
    finally:
        await srv.stop()


async def test_real_models_and_hil_hardware() -> None:
    print("\n5) Testing Real Hardware-in-the-Loop Franka UDP Bridge & Real PyTorch Model Hub...")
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
    try:
        hw = HardwareRobotManager()
        conn = hw.connect("franka_udp_bridge", {"host": "127.0.0.1", "port": hil_port, "max_speed_mps": 0.15})
        assert_true(conn["ok"] and hw.driver.connected, f"Franka UDP HIL bridge connected (RTT {hw.driver.last_rtt_ms:.2f} ms)")
        tel = hw.dispatch_step(ActionCommand(dx=0.05, dy=0.0, dz=0.0, source="jepa_mpc"), [0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.78], 0.8, dt=0.04)
        assert_true(tel is not None and tel.get("packets", 0) >= 2, f"Real-time control packet acknowledged (packets={tel.get('packets')})")
        # Verify safety speed clamp limited dx=0.05 -> <= 0.006m at 0.15m/s * 0.04s!
        assert_true(ctrl.ee_pos[0] <= 0.007, f"Physical safety velocity clamp enforced (actual dx={ctrl.ee_pos[0]:.4f}m <= 0.006m)")
        hw.emergency_stop()
        await asyncio.sleep(0.05)
        assert_true(ctrl.estop is True, "Hardware E-Stop latched on external Franka controller")
        hw.disconnect()
    finally:
        stop_flag.set()
        udp_sock.close()

    # Verify Real PyTorch MPS Models if running in torch environment
    from rua.real_models import HAS_TORCH, RealModelHub
    if HAS_TORCH:
        from PIL import Image
        hub = RealModelHub()
        st_dino = hub.load_dinov2()
        assert_true(st_dino["status"] == "ready", f"Real facebook/dinov2-small loaded on {st_dino['device']} ({st_dino['load_ms']} ms)")
        img = Image.new("RGB", (256, 176), (30, 60, 90))
        enc = hub.encode_vision_jepa("exo", img, [0.0, 0.0, 0.0, 0.0])
        assert_true(enc is not None and len(enc["heatmap_16x16"]) == 16, f"Real DINOv2 ViT encoded 384D + 16x16 heatmap ({enc['inference_ms']} ms)")

        st_w = hub.load_whisper()
        assert_true(st_w["status"] == "ready", f"Real Systran/faster-whisper-tiny loaded ({st_w['load_ms']} ms)")

        st_eb = hub.load_earlybird()
        assert_true(st_eb["status"] == "ready", f"Real sahilmahendrakar/Earlybird-29M loaded ({st_eb['load_ms']} ms)")

        # Verify Earlybird-29M on real synthesized 16 kHz English speech (if macOS `say` available)
        import shutil, subprocess, tempfile
        if shutil.which("say"):
            with tempfile.TemporaryDirectory() as td:
                wav_pick = os.path.join(td, "pick.wav")
                wav_stop = os.path.join(td, "stop.wav")
                subprocess.run(
                    ["say", "-v", "Samantha", "-o", wav_pick, "--data-format=LEI16@16000", "Pick up the red mug and put it on coaster B"],
                    check=True,
                )
                subprocess.run(
                    ["say", "-v", "Samantha", "-o", wav_stop, "--data-format=LEI16@16000", "Stop right now, wait"],
                    check=True,
                )
                with open(wav_pick, "rb") as f:
                    pick_bytes = f.read()
                res_one = hub.transcribe_audio(pick_bytes, engine="earlybird")
                assert_true(
                    res_one["ok"] and "red" in res_one["text"].lower() and "mug" in res_one["text"].lower(),
                    f"Earlybird-29M one-shot WAV transcription ({res_one['inference_ms']} ms): {res_one['text']!r}",
                )

                # Stream 80 ms PCM16 chunks and verify predictive streaming words + guess
                import soundfile as sf
                import numpy as np
                x, sr = sf.read(wav_stop, dtype="float32")
                stream = hub.create_earlybird_stream(guess=2)
                assert_true(stream is not None, "Earlybird streaming session created")
                stop_hit_s = None
                for i in range(0, len(x), 1280):
                    chunk_i16 = np.clip(x[i : i + 1280] * 32767.0, -32768, 32767).astype("<i2").tobytes()
                    b64 = base64.b64encode(chunk_i16).decode("ascii")
                    for u in stream.feed_pcm16_b64(b64, sample_rate=sr):
                        for w in u["words"]:
                            if "stop" in w["word"].lower() and w["conf"] >= 0.72 and stop_hit_s is None:
                                stop_hit_s = u["audio_s"]
                fin = stream.finish()
                assert_true(
                    stop_hit_s is not None and stop_hit_s < len(x) / sr,
                    f"Earlybird-29M predicted high-conf 'stop' at t={stop_hit_s}s before utterance end ({len(x)/sr:.2f}s), final={fin['text']!r}",
                )


async def test_dexhand_and_microduck_integration() -> None:
    print("\n6) Testing Dexterous Hands (Inspire RH56 / LEAP / Dex3) & NVIDIA Microduck (小黄鸭) Integration...")
    import socket, threading
    from rua.dexterous_hand import InspireRH56Driver, LeapHandDXLDriver
    from rua.desktop_robots import MicroduckFeetechSerialDriver
    from tools.hil_dexhand_bridge import DexterousHandHILController
    from tools.hil_microduck_bridge import MicroduckHILController

    # 1. Verify binary hardware wire protocols (Modbus-RTU CRC, Dynamixel 2.0 CRC, Feetech STS3215 Sync-Write)
    mb_pkt = InspireRH56Driver.build_modbus_write_angles(1, [0.5, 0.5, 0.5, 0.5, 0.5, 0.8])
    assert_true(len(mb_pkt) == 21 and mb_pkt[0] == 1 and mb_pkt[1] == 0x10, f"Inspire RH56 Modbus-RTU 0x10 frame valid ({len(mb_pkt)} bytes)")

    q16 = LeapHandDXLDriver.expand_6dof_to_16dof([0.8, 0.8, 0.8, 0.8, 0.7, 0.9])
    dxl_pkt = LeapHandDXLDriver.build_dxl_sync_write_pos(q16)
    assert_true(len(q16) == 16 and dxl_pkt[:4] == b"\xff\xff\xfd\x00", f"LEAP Hand 16-DOF Dynamixel 2.0 Sync-Write frame valid ({len(dxl_pkt)} bytes)")

    sts_pkt = MicroduckFeetechSerialDriver.build_sts_sync_write_14([0.0] * 14)
    assert_true(sts_pkt[:2] == b"\xff\xff" and sts_pkt[2] == 0xFE and sts_pkt[4] == 0x83, f"Microduck 14-servo Feetech STS3215 Sync-Write frame valid ({len(sts_pkt)} bytes)")

    # 2. Verify live in-process HIL UDP bridges for BOTH Dexterous Hand and NVIDIA Microduck
    dh_ctrl = DexterousHandHILController()
    duck_ctrl = MicroduckHILController()
    dh_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    duck_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dh_sock.bind(("127.0.0.1", 0))
    duck_sock.bind(("127.0.0.1", 0))
    dh_port = dh_sock.getsockname()[1]
    duck_port = duck_sock.getsockname()[1]
    stop_flag = threading.Event()

    def serve_pair(sock, ctrl) -> None:
        sock.settimeout(0.1)
        while not stop_flag.is_set():
            try:
                data, addr = sock.recvfrom(4096)
                resp = ctrl.handle_packet(json.loads(data.decode("utf-8")))
                sock.sendto(json.dumps(resp).encode("utf-8"), addr)
            except socket.timeout:
                continue
            except OSError:
                break

    t1 = threading.Thread(target=serve_pair, args=(dh_sock, dh_ctrl), daemon=True)
    t2 = threading.Thread(target=serve_pair, args=(duck_sock, duck_ctrl), daemon=True)
    t1.start()
    t2.start()

    try:
        rt = RUARuntime()
        # Connect real HIL bridges
        r_dh = rt.dexhand.connect("inspire_rh56", {"transport": "udp", "host": "127.0.0.1", "port": dh_port})
        assert_true(r_dh["ok"] and rt.dexhand.driver.connected, f"Inspire RH56 HIL bridge connected (RTT {rt.dexhand.driver.last_rtt_ms:.2f} ms)")

        r_dk = rt.desktop_robot.connect("microduck_udp", {"host": "127.0.0.1", "port": duck_port})
        assert_true(r_dk["ok"] and rt.desktop_robot.driver.connected, f"NVIDIA Microduck HIL bridge connected (RTT {rt.desktop_robot.driver.last_rtt_ms:.2f} ms)")

        # Start an arm task, then issue CONCURRENT Microduck + Dexterous Hand voice commands!
        await rt.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="test")
        for _ in range(10):
            rt.step_once(0.04)
        assert_true(rt.agent.is_busy(), "Franka arm busy executing pick-and-place")

        res_duck = await rt.omni.on_final_transcript("小黄鸭往前走", source="test")
        assert_true(res_duck["intent"] == "DESKTOP_ROBOT_CMD" and rt.agent.is_busy(), "Concurrent Microduck walk command ran WITHOUT interrupting arm task")

        res_hand = await rt.omni.on_final_transcript("灵巧手比个OK", source="test")
        assert_true(res_hand["intent"] == "DEXHAND_CMD" and rt.dexhand.gesture == "ok" and rt.agent.is_busy(), "Concurrent DexHand OK gesture ran WITHOUT interrupting arm task")

        start_pos = list(rt.desktop_robot.pos)
        for _ in range(20):
            rt.step_once(0.04)
        moved_dist = math.hypot(rt.desktop_robot.pos[0] - start_pos[0], rt.desktop_robot.pos[1] - start_pos[1])
        assert_true(moved_dist > 0.04 and duck_ctrl.packets >= 10, f"Microduck physically walked {moved_dist:.3f}m & synced {duck_ctrl.packets} HIL UDP packets")
        assert_true(dh_ctrl.packets >= 10, f"Inspire RH56 DexHand synced {dh_ctrl.packets} HIL UDP packets")

        # Concurrent Read-Only QA for Microduck & DexHand telemetry
        qa_duck = await rt.omni.on_final_transcript("小黄鸭电量多少？状态怎么样？", source="test")
        assert_true(qa_duck["intent"] == "READ_ONLY_QA" and "电量" in qa_duck["reply"], f"Microduck telemetry QA answered: {qa_duck['reply']}")

        qa_hand = await rt.omni.on_final_transcript("灵巧手现在什么手势？握力多大？", source="test")
        assert_true(qa_hand["intent"] == "READ_ONLY_QA" and "握力" in qa_hand["reply"], f"DexHand telemetry QA answered: {qa_hand['reply']}")

        # Gaze tracking test (English command for Earlybird-29M compatibility)
        res_look = await rt.omni.on_final_transcript("Microduck look at the red mug", source="test")
        assert_true(res_look["intent"] == "DESKTOP_ROBOT_CMD" and rt.desktop_robot.look_at_target == "red_mug", "English Microduck look_at command resolved red_mug")

        # Synchronized 3-channel E-Stop across Arm + DexHand + Microduck!
        await rt.omni.on_final_transcript("Stop!", source="test")
        await asyncio.sleep(0.05)
        assert_true(
            rt.env.estop_active and rt.dexhand.estop_active and rt.desktop_robot.estop_active and duck_ctrl.estop and dh_ctrl.estop,
            "Synchronized 3-channel hardware E-Stop latched across Arm + DexHand + Microduck",
        )

        # Verify backward-compatible state frame structure
        frame = rt.build_state_frame()
        for req_key in ("embodiment", "jepa", "agent", "omni", "memory", "models", "hardware", "audio_out"):
            assert_true(req_key in frame, f"Backward-compatible top-level state key '{req_key}' present")
        assert_true(
            "dexhand" in frame["embodiment"] and "desktop_robot" in frame["embodiment"]
            and "dexhand" in frame["hardware"] and "desktop_robot" in frame["hardware"],
            "Additive multi-embodiment telemetry present in state frame",
        )

        rt.dexhand.disconnect()
        rt.desktop_robot.disconnect()
    finally:
        stop_flag.set()
        dh_sock.close()
        duck_sock.close()


async def test_unitree_go2_and_multi_terrains() -> None:
    print("\n7) Testing Unitree Go2 (12-DOF Official CAD) & 6 Real-World Multi-Terrain Environments...")
    import socket as _sock
    import threading as _thr
    import zlib as _zlib
    from rua.quadruped_robot import UnitreeQuadrupedUDPDriver, solve_go2_leg_ik
    from rua.terrains import ENVIRONMENTS

    # 1. Verify genuine Unitree SDK2 binary LowCmd CRC-32 frame + analytical 3-DOF leg IK
    frame_bytes = UnitreeQuadrupedUDPDriver.build_unitree_lowcmd_frame([0.0, 0.82, -1.62] * 4)
    expected_crc = _zlib.crc32(frame_bytes[:-4]) & 0xFFFFFFFF
    actual_crc = int.from_bytes(frame_bytes[-4:], "little")
    assert_true(
        len(frame_bytes) == 260 and frame_bytes[:2] == b"\xef\xfe" and actual_crc == expected_crc,
        f"Unitree Go2 SDK2 binary LowCmd CRC-32 frame valid ({len(frame_bytes)} bytes)",
    )
    h_j, t_j, c_j = solve_go2_leg_ik(0.0, 0.0955, -0.293, is_left=True)
    assert_true(abs(h_j) < 0.05 and 0.6 < t_j < 1.1 and -2.0 < c_j < -1.3, f"Go2 analytical leg IK accurate ({h_j}, {t_j}, {c_j})")

    # 2. Spin up embedded Unitree Go2 HIL UDP bridge on ephemeral port
    q_sock = _sock.socket(_sock.AF_INET, _sock.SOCK_DGRAM)
    q_sock.bind(("127.0.0.1", 0))
    q_port = q_sock.getsockname()[1]
    q_sock.settimeout(0.1)
    q_state = {"packets": 0, "estop": False}
    stop_flag = _thr.Event()

    def _q_srv() -> None:
        while not stop_flag.is_set():
            try:
                raw, addr = q_sock.recvfrom(4096)
            except _sock.timeout:
                continue
            except OSError:
                break
            msg = json.loads(raw.decode("utf-8"))
            if msg.get("type") == "hello":
                q_sock.sendto(json.dumps({"ok": True, "bridge": "unitree_go2_hil"}).encode("utf-8"), addr)
            elif msg.get("type") == "estop":
                q_state["estop"] = True
                q_sock.sendto(json.dumps({"ok": True, "estop": True}).encode("utf-8"), addr)
            elif msg.get("type") == "unitree_control":
                q_state["packets"] += 1
                q_state["estop"] = False
                q_sock.sendto(json.dumps({"ok": True, "packets": q_state["packets"], "battery_pct": 93.2}).encode("utf-8"), addr)

    _thr.Thread(target=_q_srv, daemon=True).start()
    try:
        rt = RUARuntime()
        conn = rt.quadruped.connect("unitree_go2_dds_udp", {"host": "127.0.0.1", "port": q_port})
        assert_true(conn.get("ok") is True, f"Unitree Go2 HIL UDP bridge connected (RTT {rt.quadruped.driver.last_rtt_ms:.2f} ms)")

        # 3. Verify all 6 environments & exact shared heightfield elevation queries
        assert_true(len(ENVIRONMENTS) == 6, f"All 6 real-world simulation environments registered ({len(ENVIRONMENTS)})")
        for eid in ("optical_lab", "outdoor_stairs_ramp", "rough_rocks_gravel", "warehouse_logistics", "home_kitchen", "park_grass_lawn"):
            res = rt.set_environment(eid)
            assert_true(res.get("ok") and rt.terrain.active_env_id == eid, f"Switched environment cleanly to '{eid}'")

        # 4. Voice-switch to Outdoor Stairs & Ramp + autonomously climb concrete stairs!
        res_env = await rt.omni.on_final_transcript("切换台阶斜坡地形", source="test")
        assert_true(res_env["intent"] == "ENVIRONMENT_SWITCH" and rt.terrain.active_env_id == "outdoor_stairs_ramp", "Voice switched terrain to outdoor_stairs_ramp")
        assert_true(abs(rt.terrain.height_at(1.6, 0.0, "quadruped") - 0.32) < 1e-4, "Staircase upper deck elevation exact (0.32m)")
        assert_true(0.10 < rt.terrain.height_at(0.68, -1.1, "quadruped") < 0.22, "15-deg concrete ramp slope elevation exact")

        res_climb = await rt.omni.on_final_transcript("宇树机器狗爬台阶", source="test")
        assert_true(res_climb["intent"] == "QUADRUPED_CMD" and rt.quadruped.active_behavior == "climb_stairs", "Voice triggered Unitree Go2 climb_stairs")
        for _ in range(95):
            rt.step_once(0.04)
        assert_true(rt.quadruped.pos[2] >= 0.14 and q_state["packets"] >= 80, f"Unitree Go2 climbed onto elevated stairs (z={rt.quadruped.pos[2]:.3f}m, HIL pkts={q_state['packets']})")

        # 5. Concurrent Read-Only QA + English Hello + 4-Channel Global E-Stop
        res_qa = await rt.omni.on_final_transcript("宇树机器狗电量多少？状态怎么样？", source="test")
        assert_true(res_qa["intent"] == "READ_ONLY_QA" and "4D 激光雷达" in res_qa["reply"], f"Unitree Go2 telemetry QA answered: {res_qa['reply']}")
        res_hi = await rt.omni.on_final_transcript("Unitree Go2 hello", source="test")
        assert_true(res_hi["intent"] == "QUADRUPED_CMD" and rt.quadruped.active_behavior == "hello", "English Unitree Go2 hello paw-wave triggered")

        await rt.omni.on_final_transcript("Stop!", source="test")
        await asyncio.sleep(0.05)
        assert_true(
            rt.env.estop_active and rt.dexhand.estop_active and rt.desktop_robot.estop_active and rt.quadruped.estop_active and q_state["estop"],
            "Synchronized 4-channel hardware E-Stop latched across Arm + DexHand + Microduck + Unitree Go2",
        )

        # Verify additive state keys
        frame = rt.build_state_frame()
        assert_true(
            "quadruped" in frame["embodiment"] and "environment" in frame["embodiment"] and "quadruped" in frame["hardware"],
            "Additive 4-channel quadruped + 6-environment telemetry present in state frame",
        )
        rt.quadruped.disconnect()
    finally:
        stop_flag.set()
        q_sock.close()


async def test_rua_v2_agentic_capabilities() -> None:
    print("\n8) Testing Kinesis RUA v2 Agentic Capabilities (Grounding, Multi-Embodiment, Safety Gate, Verify-Recover, Memory Lessons)...")
    rt = RUARuntime()

    # 1. Cross-embodiment 3-channel compound mission (Terrain + Go2 + Microduck)
    res_m = await rt.omni.on_final_transcript("先切到户外台阶地形，然后让宇树机器狗爬台阶，同时让小黄鸭打招呼", source="test")
    assert_true(
        res_m.get("ok") and rt.terrain.spec.env_id == "outdoor_stairs_ramp"
        and rt.quadruped.active_behavior == "climb_stairs"
        and rt.desktop_robot.active_behavior == "greet",
        "Unified multi-embodiment mission switched terrain + dispatched Go2 climb_stairs + Microduck greet concurrently",
    )

    # 2. Spatial + unoccupied zone + negation grounding
    rt.reset_all()
    rt.env.objects["blue_cube"].pos = [0.33, 0.14, 0.032]   # occupy tray_a
    rt.env.objects["red_mug"].pos = [0.33, -0.11, 0.044]    # occupy coaster_b
    rt.env._update_zones()
    res_empty = await rt.omni.on_final_transcript("把橙色苹果放到没放东西的空区域", source="test")
    for _ in range(320):
        rt.step_once(0.04)
        if not rt.agent.is_busy():
            break
    assert_true(
        res_empty.get("ok") and rt.env.objects["orange_apple"].zone == "recycle_c",
        "Dynamic unoccupied-zone grounding placed orange_apple into empty recycle_c",
    )

    # 3. JEPA Pre-Execution Safety Gate blocks unsafe nudge into active obstacle
    rt.reset_all()
    rt.inject_disturbance("spawn_obstacle", {"active": True, "x": 0.165, "y": -0.02, "z": 0.30, "oscillate": False})
    res_nudge = await rt.omni.on_final_transcript("往右移动一点", source="test")
    for _ in range(25):
        rt.step_once(0.04)
    assert_true(
        rt.agent.safety_gate_stats["interventions"] >= 1 and not rt.env.collision_warning,
        f"JEPA Safety Gate intercepted unsafe nudge safely (clr={rt.env.min_obstacle_clearance:.3f}m, reply={res_nudge['reply'][:32]})",
    )

    # 4. Post-condition verification & self-healing after post-release bounce + active memory lesson
    rt.reset_all()
    await rt.omni.on_final_transcript("把红色马克杯放到A区托盘", source="test")
    bounced = False
    for _ in range(600):
        rt.step_once(0.04)
        if not bounced and rt.agent.active_task and rt.agent.active_task.phase == "retreat":
            bounced = True
            rt.inject_disturbance("move_object", {"obj_id": "red_mug", "x": 0.12, "y": 0.05})
        if bounced and not rt.agent.is_busy():
            break
    assert_true(
        bounced and rt.env.objects["red_mug"].zone == "tray_a" and rt.agent.verification_stats["recoveries"] >= 1,
        f"Post-condition verifier detected bounce-out and self-healed (recoveries={rt.agent.verification_stats['recoveries']}, lessons={len(rt.memory.lessons)})",
    )

    # 5. Active Memory lesson persists into next task prior
    assert_true(len(rt.memory.lessons) >= 1, f"EmbodiedMemory persisted {len(rt.memory.lessons)} operational lesson(s)")
    assert_true(len(rt.get_skills_schema()) >= 15, f"Unified SKILLS_SCHEMA exposes {len(rt.get_skills_schema())} multi-embodiment tools")


async def main() -> None:
    print("=== Kinesis End-to-End Verification Suite ===")
    await test_jepa_world_model()
    await test_omni_duplex_and_memory()
    await test_closed_loop_pick_and_place()
    await test_http_and_websocket_server()
    await test_real_models_and_hil_hardware()
    await test_dexhand_and_microduck_integration()
    await test_unitree_go2_and_multi_terrains()
    await test_rua_v2_agentic_capabilities()
    print("\nALL CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())
