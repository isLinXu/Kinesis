"""Camera-in-the-loop bench. In-process by default. Optional private loopback UDP bridge."""
import argparse
import json
from pathlib import Path
import socket
import sys
import threading
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.phase5_fixture import ANCHORS, TOOL, boards, scene
from rua.acceptance import VisualTrial
from rua.calibration import fit
from rua.embodiment import ActionCommand
from rua.real_robots import FrankaUDPBridgeAdapter
from rua.table_vision import TableVision
from tools.hil_robot_bridge import FrankaHILController


def config(profile):
    return dict(enabled=True, profile=profile, anchors=ANCHORS, heights=dict(blue_cube=.06),
                tool_offset=list(TOOL))


def exercise(profile, ctrl, case, driver=None):
    camera = TableVision.configure(config(profile))
    if driver:
        if driver.peer_kind != "hil" or driver.session != ctrl.session or not driver.table_frame:
            raise RuntimeError("Not the private HIL peer")
        state = driver.last_telemetry
    else:
        state = ctrl.handle_packet({"type":"ping"})
    trial = None
    start = time.monotonic()
    for i in range(100):
        if driver:
            time.sleep(max(0., start+i*.04-time.monotonic()))
        at = time.monotonic() if driver else i*.04
        tcp = state["ee_pos"]
        extra = {}
        goal = [.038, -.02]
        if i >= 19:
            if case == "shift":
                goal[1] += min(4, i-18)*.003
            elif case == "occlusion":
                extra["hide"] = (10,)
            elif case == "tool_bias":
                extra["offset"] = .014
            elif case == "reference":
                extra["drift"] = .018
        image = scene(tcp, goal, **extra)
        measured = camera.measure(image, "fixture:rig", tcp[2])
        capture = SimpleNamespace(sample=SimpleNamespace(seq=i, at=at, source="franka_feedback", proprio=tcp))
        now = time.monotonic() if driver else at+.005
        camera.accept(measured, at, "synthetic", capture, now)
        if i < 2:
            continue
        if trial is None:
            trial = VisualTrial("blue_cube", "hil", ctrl.session, now=now)
        delta = trial.update(camera.snapshot(now), tcp, state["session"], now)
        if trial.phase in ("blocked", "aligned"):
            break
        if driver:
            state = driver.send_command(ActionCommand(dx=delta[0], dy=delta[1], source="hil_visual"),
                                        state["q"], state["gripper"], .04)
            if not state:
                trial.stop("bridge_error")
                break
        else:
            state = ctrl.handle_packet(dict(type="control", session=ctrl.session, seq=i,
                                            source="hil_visual", ee_delta=[*delta, 0.] if case != "stall" else [0.]*3,
                                            target_q=state["q"], gripper=state["gripper"]))
    else:
        trial.stop("test_timeout")
    if driver:
        driver.send_estop()
        for _ in range(50):
            if ctrl.estop:
                break
            time.sleep(.002)
    else:
        ctrl.handle_packet({"type":"estop"})
    report = trial.report(True)
    report.update(stop_confirmed=ctrl.estop, case=case, transport="udp" if driver else "in_process")
    return report


def loopback(profile, case):
    # No host/port option. Only the HIL peer created here may receive a command.
    ctrl = FrankaHILController()
    done = threading.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.settimeout(.02)
        def serve():
            while not done.is_set():
                try:
                    raw, addr = sock.recvfrom(4096)
                except socket.timeout:
                    ctrl.check_watchdog()
                    continue
                sock.sendto(json.dumps(ctrl.handle_packet(json.loads(raw))).encode(), addr)
        worker = threading.Thread(target=serve, daemon=True)
        worker.start()
        driver = FrankaUDPBridgeAdapter("127.0.0.1", sock.getsockname()[1])
        try:
            if not driver.connect()["ok"]:
                raise RuntimeError(driver.last_error)
            return exercise(profile, ctrl, case, driver)
        finally:
            driver.disconnect()
            done.set()
            worker.join(timeout=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loopback", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    profile = fit(boards(), "fixture:rig", origin="fixture")
    expected = dict(static="", shift="", occlusion="missing_evidence", tool_bias="tool_disagreement",
                    reference="unpaired_or_stale", stall="no_progress")
    reports = []
    for case, reason in expected.items():
        report = exercise(profile, FrankaHILController(), case)
        reports.append(report)
        print(case, report["phase"], report["reason"], report["samples"], report["last"]["error_mm"])
        if report["reason"] != reason or not report["stop_confirmed"] or (not reason and report["phase"] != "aligned"):
            raise RuntimeError(case)
    if args.loopback:
        for case in ("shift", "occlusion"):
            report = loopback(profile, case)
            print("UDP", case, report["phase"], report["reason"], report["stop_confirmed"])
            if report["reason"] != expected[case] or not report["stop_confirmed"]:
                raise RuntimeError(case)
            reports.append(report)
    if args.save:
        with args.save.open("x") as out:
            json.dump(dict(profile=profile, trials=reports), out, allow_nan=False, indent=2)
