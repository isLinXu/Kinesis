"""Deterministic alignment tests independent of torch, peripherals and the network."""
import unittest
from unittest.mock import patch

import numpy as np

from rua.embodiment import ActionCommand
from rua.franka_kinematics import _quat_to_rot, _rz
from rua.vision_sync import VisionSync, quaternion_xyzw


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.sync = VisionSync()
        self.arm = dict(state_source="simulation", ee_pos=[.1, -.1, .25], gripper=.75)
        self.record(1)

    def record(self, seq):
        self.sync.record(seq, seq*.04, self.arm, _rz(seq*.05),
                         ActionCommand(dx=.001*seq, gripper_cmd=1))

    def view(self, seq, cam, batch=1, stream=1, now=.3):
        cap = self.sync.capture(now, "rendered_control", seq, batch, stream)
        return self.sync.pair(cam, cap, np.full(448, int(cam == "wrist")), now)

    def test_quaternion_and_fingers(self):
        for q in np.eye(4):
            r = _quat_to_rot(q[3], *q[:3])
            np.testing.assert_allclose(quaternion_xyzw(r), q)
        self.record(2)
        sample = self.sync.history[-1]
        self.assertEqual(sample.proprio[:3], tuple(self.arm["ee_pos"]))
        self.assertEqual(sample.proprio[7:], (.03, -.03))
        np.testing.assert_allclose(sample.action, [.04, 0, 0, 0, 0, .1, -1], atol=1e-6)

    def test_causal_lookup_and_no_fallback_for_missing_sequence(self):
        self.record(2)
        self.assertEqual(self.sync.capture(.079, "camera_read").sample.seq, 1)
        self.assertIsNone(self.sync.capture(.079, "rendered_control", 2))
        self.assertIsNone(self.sync.capture(.5, "camera_read"))
        self.assertIsNone(self.sync.capture(1.2, "rendered_control", 1))

    def test_dual_order_and_intervening_actions(self):
        self.assertIsNone(self.view(1, "wrist"))
        self.sync.latest = self.view(1, "exo")
        for seq in range(2, 6):
            self.record(seq)
        self.assertIsNone(self.view(4, "exo"))
        pair = self.view(4, "wrist")
        self.assertEqual(pair.sample.seq, 4)
        np.testing.assert_allclose([a[0] for a in pair.actions], [.04, .06, .08])
        self.assertEqual(pair.vector[:448].sum(), 0)
        self.assertEqual(pair.vector[448:].sum(), 448)
        self.sync.latest = pair
        self.assertIsNone(self.view(3, "wrist"))
        self.assertEqual(self.sync.reason, "out_of_order")

    def test_skew_stream_and_batch(self):
        self.record(5)
        self.view(1, "exo")
        self.assertIsNone(self.view(5, "wrist"))
        self.assertIsNone(self.view(5, "exo", stream=2))
        self.assertIsNone(self.view(5, "exo", batch=2))
        self.assertIsNotNone(self.view(5, "wrist", batch=2))

    def test_missing_transition_breaks_rollout(self):
        self.view(1, "exo")
        self.sync.latest = self.view(1, "wrist")
        self.record(3)
        self.view(3, "exo")
        self.assertFalse(self.view(3, "wrist").actions)

    def test_epoch_invalidated_on_fault_and_reset(self):
        from rua.runtime import RUARuntime
        rt = RUARuntime()
        rt.step_once()
        old = rt.models.vision_sync
        self.assertEqual(old.history[-1].seq, rt.build_state_frame()["control_seq"])
        rt.hardware.trip("test")
        rt.step_once()
        self.assertIsNot(old, rt.models.vision_sync)
        self.assertFalse(rt.models.vision_sync.history)
        rt.reset_all()
        self.assertFalse(rt.models.vision_sync.history)


class RuntimeSyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_delayed_render_and_native_camera_clock(self):
        from rua.runtime import RUARuntime
        rt = RUARuntime()
        rt.models.models_status["dinov2_jepa"]["status"] = "ready"
        with patch.object(rt.models, "encode_vision_jepa", return_value={}) as encode:
            with patch("rua.runtime.time.monotonic", return_value=1.0):
                rt.step_once()
            with patch("rua.runtime.time.monotonic", return_value=1.04):
                rt.step_once()
            await rt.process_vision_frame_async("exo", "YWJj", control_seq=1, received_at=1.1)
            capture = encode.call_args.args[-1]
            self.assertEqual(capture.sample.seq, 1)
            self.assertEqual(capture.clock, "rendered_control")
            rt.cameras.slots["wrist"]["mode"] = "opencv"
            with patch.object(rt.cameras, "timed_frame", return_value=(b"native", 1.03)):
                await rt.process_vision_frame_async("wrist", "YWJj", control_seq=2, received_at=1.1)
            self.assertEqual(encode.call_args.args[1], b"native")
            capture = encode.call_args.args[-1]
            self.assertEqual(capture.sample.seq, 1)
            self.assertEqual(capture.clock, "camera_read")
