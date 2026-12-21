"""Deterministic timing and Franka bridge feedback regressions."""

import json
import socket
import unittest
from unittest.mock import patch

from rua.control_timing import ControlTiming
from rua.real_robots import ActionCommand, FrankaUDPBridgeAdapter, HardwareRobotManager
from tools.hil_robot_bridge import FrankaHILController


class TimingTests(unittest.TestCase):
    def test_work_and_period_are_separate_and_windowed(self):
        timing = ControlTiming(25, window=100)
        for i in range(101):
            timing.begin(i * .05, 25)
            timing.finish(i / 1000)
        stats = timing.snapshot()
        self.assertEqual(stats["work_ms"], {"p50": 50, "p95": 95, "p99": 99, "p100": 100})
        self.assertEqual(stats["work_overruns"], 60)
        self.assertEqual(stats["period_ms"]["p99"], 50)
        timing.begin(7, 50)
        self.assertIsNone(timing.snapshot()["period_ms"])
        self.assertEqual(timing.snapshot()["samples"], 0)


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.ctrl = FrankaHILController()
        self.driver = FrankaUDPBridgeAdapter()
        sock = patch("rua.real_robots.socket.socket")
        self.sock = sock.start().return_value
        self.addCleanup(sock.stop)
        self.addCleanup(self.driver.disconnect)
        clock = patch("rua.real_robots.time.perf_counter", return_value=1)
        clock.start()
        self.addCleanup(clock.stop)
        age = patch("rua.real_robots.time.monotonic", return_value=1)
        self.clock = age.start()
        self.addCleanup(age.stop)

    def connect(self, legacy=False):
        pong = self.ctrl.handle_packet({"type": "ping"})
        if legacy:
            del pong["supports_seq"]
            del pong["session"]
        self.sock.recv.return_value = json.dumps(pong).encode()
        self.assertTrue(self.driver.connect()["ok"])
        self.assertEqual(self.feedback()["state"], "waiting")

    def feedback(self):
        return self.driver.status()["feedback"]

    def send(self):
        return self.driver.send_command(ActionCommand(dx=.01, dy=0, dz=0), [0.] * 7, .5, .04)

    def control(self, seq):
        return {"type": "control", "seq": seq, "session": self.ctrl.session,
                "ee_delta": [0, 0, 0], "target_q": self.ctrl.q, "gripper": 1}

    def reply(self, seq):
        return json.dumps(self.ctrl.handle_packet(self.control(seq))).encode()

    def test_late_packet_timeout_and_recovery(self):
        self.connect()
        self.sock.recv.side_effect = [
            self.reply(1), socket.timeout(), self.reply(2),
            self.reply(3),
        ]
        self.assertEqual(self.send()["seq"], 1)
        self.assertEqual(self.feedback()["state"], "fresh")
        self.assertEqual(self.feedback()["max_joint_error_rad"], 2.52)
        self.assertIsNone(self.send())
        self.assertEqual(self.driver.last_telemetry["seq"], 1)
        self.assertEqual(self.feedback()["state"], "stale")
        self.assertEqual(self.send()["seq"], 3)
        self.assertEqual(self.feedback()["consecutive_misses"], 0)
        self.assertEqual(self.feedback()["timeouts"], 1)
        self.assertEqual(self.driver.last_error, "")
        self.clock.return_value = 1.3
        self.assertEqual(self.feedback()["state"], "stale")

    def test_invalid_state(self):
        self.connect()
        reply = json.loads(self.reply(1))
        reply["q"][0] = float("nan")
        self.sock.recv.return_value = json.dumps(reply).encode()
        self.assertIsNone(self.send())
        self.assertEqual(self.feedback()["state"], "stale")

    def test_legacy_bridge(self):
        self.connect(legacy=True)
        self.sock.recv.return_value = self.reply(1)
        self.assertIsNotNone(self.send())
        self.assertEqual(self.feedback()["state"], "unverified")


    def manager(self):
        hw = HardwareRobotManager()
        hw.driver = self.driver
        hw.active_mode = self.driver.driver_name
        return hw

    def test_estimate_velocity_and_latched_timeout(self):
        self.connect()
        hw = self.manager()
        sample = {"robot": {"ee_pos": [0, 0, 0], "estop": False}}
        self.sock.recv.return_value = self.reply(1)
        self.send()
        self.clock.return_value = 1.04
        self.ctrl.ee_pos[0] += .004
        self.sock.recv.return_value = self.reply(2)
        self.send()
        arm = hw.estimate(sample)["robot"]
        self.assertEqual(arm["state_source"], "franka_feedback")
        self.assertEqual(arm["ee_vel"], [.1, 0, 0])
        self.assertEqual(arm["joint_angles"], self.ctrl.q)
        self.assertEqual(sample["robot"]["ee_pos"], [0, 0, 0])
        self.sock.recv.side_effect = socket.timeout()
        hw.dispatch_step(ActionCommand(), self.ctrl.q, 1, .04)
        self.assertTrue(hw.fault)
        self.assertTrue(hw.estimate(sample)["robot"]["estop"])
        self.assertEqual(json.loads(self.sock.send.call_args.args[0])["type"], "estop")
        self.sock.send.reset_mock()
        hw.dispatch_step(ActionCommand(), self.ctrl.q, 1, .04)
        self.sock.send.assert_not_called()

    def test_stale_state_prevents_next_command(self):
        self.connect()
        hw = self.manager()
        self.sock.recv.return_value = self.reply(1)
        self.send()
        self.clock.return_value += .26
        hw.dispatch_step(ActionCommand(dx=.005), self.ctrl.q, 1, .04)
        self.assertEqual(hw.fault, "feedback_timeout")
        self.assertEqual(self.driver.commands_sent, 1)

    def test_bridge_silence_latches_until_local_restart(self):
        first = {**self.control(1), "ee_delta": [.001, 0, 0]}
        self.ctrl.handle_packet(first)
        self.clock.return_value += .1
        self.ctrl.handle_packet(first)
        self.clock.return_value += .16
        self.assertTrue(self.ctrl.check_watchdog())
        self.ctrl.handle_packet({**first, "seq": 2})
        self.assertEqual(self.ctrl.ee_pos[0], .001)
        self.assertEqual(self.ctrl.stop_reason, "control_timeout")
        self.sock.recv.return_value = json.dumps(self.ctrl.handle_packet({"type": "ping"})).encode()
        self.assertFalse(self.driver.connect()["ok"])

    def test_remote_stop_rejects_motion(self):
        self.ctrl.handle_packet({"type": "estop"})
        self.ctrl.handle_packet({"type": "control", "seq": 1, "ee_delta": [.01, 0, 0]})
        self.assertTrue(self.ctrl.estop)
        self.assertEqual(self.ctrl.ee_pos[0], 0)

    def test_runtime_planning_and_fault_hold(self):
        from rua.runtime import RUARuntime
        rt = RUARuntime()
        self.connect()
        rt.hardware = self.manager()
        self.ctrl.ee_pos[0] = .032
        self.sock.recv.return_value = self.reply(1)
        arm = rt.step_once()["robot"]
        self.assertEqual(arm["state_source"], "franka_feedback")
        self.assertEqual(arm["ee_pos"][0], .032)
        self.assertEqual(self.driver.commands_sent, 1)
        self.sock.recv.side_effect = socket.timeout()
        with patch.object(rt.agent, "tick", return_value=ActionCommand()) as tick:
            stopped = rt.step_once()
            self.assertEqual(tick.call_args.args[0]["robot"]["ee_pos"][0], .032)
        self.assertTrue(stopped["robot"]["estop"])
        self.assertFalse(rt.agent.resume_suspended()[0])
        self.sock.send.reset_mock()
        rt.reset_all()
        rt.env.clear_estop()
        rt.step_once()
        self.assertTrue(rt.env.estop_active)
        self.sock.send.assert_not_called()
        self.assertTrue(rt.build_state_frame()["hardware"]["robot"]["fault"])
        self.assertTrue(rt.hardware.connect("sim_franka", {})["ok"])
        self.assertFalse(rt.hardware.fault)

    def test_prior_session_cannot_start_restarted_bridge(self):
        old = {**self.control(8), "ee_delta": [.01, 0, 0]}
        fresh = FrankaHILController()
        self.assertEqual(fresh.handle_packet(old)["type"], "error")
        self.assertIsNone(fresh.last_control)
        self.assertEqual(fresh.ee_pos[0], 0)

    def test_probe_and_explicit_resume(self):
        from rua.runtime import RUARuntime
        rt = RUARuntime()
        self.connect()
        rt.hardware = self.manager()
        rt.agent.awaiting_arm_resume = True
        rt.step_once()
        self.assertEqual(self.driver.commands_sent, 0)
        self.assertTrue(rt.agent.resume_suspended()[0])
        self.ctrl.gripper = .3
        self.sock.recv.side_effect = lambda size: json.dumps(self.ctrl.handle_packet(
            json.loads(self.sock.send.call_args.args[0]))).encode()
        self.assertEqual(rt.step_once()["robot"]["gripper"], .3)
        rt.agent.suspend_active("stop")
        self.assertEqual(rt.hardware.fault, "operator_stop")
        self.assertFalse(rt.agent.resume_suspended()[0])


class ArmConnectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_connect_paused_and_return_to_sim(self):
        from rua.runtime import RUARuntime
        rt = RUARuntime()
        rt._running = True
        ctrl = FrankaHILController()
        with patch("rua.real_robots.socket.socket") as factory:
            sock = factory.return_value
            sock.recv.side_effect = lambda size: json.dumps(ctrl.handle_packet(
                json.loads(sock.send.call_args.args[0]))).encode()
            with patch("rua.real_robots.time.perf_counter", return_value=1):
                result = await rt.connect_arm("franka_udp_bridge", {})
                self.assertTrue(result["ok"])
                rt.step_once()
                self.assertTrue(rt.env.estop_active)
                self.assertIsNone(ctrl.last_control)
                self.assertTrue(rt.agent.resume_suspended()[0])
                self.assertEqual(rt.step_once()["robot"]["state_source"], "franka_feedback")
                self.assertEqual(ctrl.last_seq, 1)
                await rt.connect_arm("sim_franka", {})
                sock.close.assert_called_once()
                self.assertEqual(rt.step_once()["robot"]["state_source"], "simulation")
        await rt.stop()
