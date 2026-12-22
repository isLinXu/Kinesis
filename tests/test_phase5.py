"""Lens calibration, capture provenance, visual servo and shadow-only station contracts."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, patch

import cv2
import numpy as np

from benchmarks.phase5_fixture import ANCHORS, K, boards, scene
from benchmarks.run_phase5 import config, exercise
from rua.acceptance import VisualTrial
from rua.calibration import fit, validate
from rua.config import RUAConfig
from rua.embodiment import ActionCommand
from rua.real_robots import FrankaUDPBridgeAdapter
from rua.runtime import RUARuntime
from rua.table_vision import TableVision
from rua.ws_server import RUAWebServer
from tools.hil_robot_bridge import FrankaHILController


def setUpModule():
    global profile
    profile = fit(boards(), "fixture:rig", origin="fixture")


class CalibrationTests(unittest.TestCase):
    def test_independent_holdout(self):
        self.assertEqual(profile["quality"]["test_views"], 4)
        self.assertLess(profile["quality"]["worst_test_rms_px"], .3)
        self.assertTrue(np.allclose(profile["K"], K, atol=3))

    def test_bad_data(self):
        im = next(boards())[0]
        for images in ([(im, False)], [(im, False), (im, True)], [(im, False), (im[:400], True)]):
            with self.assertRaises(ValueError):
                fit(images, "fixture:test")
        for override in [dict(dist=[np.nan]*5),dict(K=np.eye(3)),dict(size=[0, 0]),
                         dict(quality=dict(profile["quality"], worst_test_rms_px=3.))]:
            with self.assertRaises(ValueError):
                validate({**profile, **override})

    def test_intersect_at_known_heights(self):
        view = TableVision.configure(config(profile))
        for tcp in ((0., -.02, .30), (.025, -.01, .26), (-.035, .01, .32)):
            frame = view.measure(scene(tcp, [.22, -.17]), "fixture:rig", tcp[2])
            self.assertEqual(frame["status"], "observed")
            np.testing.assert_allclose(frame["objects"]["blue_cube"], [.22, -.17], atol=.0025)
            np.testing.assert_allclose(frame["tool_xy"], tcp[:2], atol=.003)

    def test_source_and_size(self):
        view = TableVision.configure(config(profile))
        jpeg = scene([0, -.02, .3], [.038, -.02])
        self.assertEqual(view.measure(jpeg, "opencv:1", .3)["status"], "device_mismatch")
        other = cv2.imencode(".jpg", np.zeros((480, 640),np.uint8))[1].tobytes()
        self.assertEqual(view.measure(other, "fixture:rig", .3)["status"], "resolution_mismatch")
        for change in [dict(heights=dict(blue_cube=-.2)), dict(tool_offset=[1.,0.,0.])]:
            with self.assertRaises(ValueError):
                TableVision.configure(dict(config(profile), **change))


class ServoTests(unittest.TestCase):
    def test_shift_relocks_without_contact(self):
        ctrl = FrankaHILController()
        out = exercise(profile, ctrl, "shift")
        self.assertEqual(out["phase"], "aligned")
        self.assertTrue(out["stop_confirmed"])
        self.assertEqual(out["aligned_frames"], 5)
        self.assertGreater(out["relocks"], 0)
        self.assertTrue(all(np.linalg.norm(row["delta_xy"]) <= .00201 for row in out["trace"]))
        self.assertTrue(all(row["delta_xy"] == [0.,0.] for row in out["trace"][:10]))
        self.assertEqual(ctrl.ee_pos[2], .3)
        self.assertEqual(ctrl.gripper, 1.)
        self.assertFalse(out["physical_acceptance"])

    def test_negative_controls(self):
        for case,reason in [("occlusion","missing_evidence"),("reference","unpaired_or_stale"),
                            ("tool_bias","tool_disagreement"),("stall","no_progress")]:
            with self.subTest(case=case):
                state = exercise(profile, FrankaHILController(), case)
                self.assertEqual(state["phase"],"blocked")
                self.assertEqual(state["reason"],reason)
                self.assertEqual(state["suggested_xy"], [0., 0.])
                self.assertTrue(state["stop_confirmed"])

    def test_timeout_session_reject_and_latch(self):
        for session,now,reason in (("other",.05,"session_changed"),("s",.26,"camera_timeout")):
            t = VisualTrial("blue_cube", "hil", "s", now=0)
            self.assertEqual(t.update({}, [], session, now), (0.,0.))
            self.assertEqual(t.update({}, [], "s", now+.01), (0.,0.))
            self.assertEqual(t.reason, reason)

    def test_synthetic_never_physical(self):
        t = VisualTrial("blue_cube","physical_declared","s",now=0)
        t.update(dict(calibration=dict(origin="fixture"),mode="opencv"), [], "s", .01)
        self.assertEqual(t.reason,"unqualified_source")


class StationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.rt = RUARuntime(RUAConfig())
        self.api = RUAWebServer(self.rt)
        self.api._send_http = AsyncMock()

    async def call(self, route, body=None, status=200):
        await self.api._handle_api(None,"GET" if body is None else "POST","/v1/"+route,
                                   b"" if body is None else json.dumps(body).encode())
        _, code, _, raw = self.api._send_http.await_args.args[:4]
        self.assertEqual(code,status,raw[:150])
        return json.loads(raw)

    async def test_rig_cli_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("fit", "test"):
                (root / split).mkdir()
            for i, (image, hold) in enumerate(boards()):
                path = root / ("test" if hold else "fit") / f"{i:02}.png"
                self.assertTrue(cv2.imwrite(str(path), image))
            settings = config(profile)
            rig = root / "measured.json"
            rig.write_text(json.dumps({k: settings[k] for k in ("anchors", "heights", "tool_offset")}))
            output = root / "import.json"
            script = Path(__file__).resolve().parents[1] / "tools/calibrate_camera.py"
            # Stand-in camera ID and temporary output only. No actual device.
            subprocess.run([sys.executable, "-B", str(script), tmp, "--device", "opencv:998",
                            "--rig", str(rig), "--output", str(output)], check=True, capture_output=True)
            self.rt.cameras.slots["exo"] = dict(mode="opencv", source="998")
            state = await self.call("vision/table", json.loads(output.read_text()))
            self.assertLess(state["calibration"]["validation_px"], .25)
            self.assertEqual(self.rt.table_vision.tool_offset, settings["tool_offset"])

    async def test_refuse_unqualified_start(self):
        await self.call("vision/table", config(profile), 400)
        await self.call("transfer/observe",dict(action="start",target="blue_cube"),409)
        self.assertFalse((await self.call("transfer/observe"))["motion_authorized"])
        self.rt.reference_guard = True
        await self.call("vision/table",dict(enabled=False),409)

    async def test_observation_never_dispatches(self):
        rt = self.rt
        rt.cameras.slots["exo"] = dict(mode="opencv",source="0")
        # Stub the profile and peer declarations to test the read-only integration.
        await self.call("vision/table", config(dict(profile, origin="captured", device="opencv:0")))
        driver = FrankaUDPBridgeAdapter()
        driver.connected = driver.table_frame = driver._supports_seq = True
        driver.session = "station"
        driver.peer_kind = "physical_declared"
        driver.last_telemetry = FrankaHILController().handle_packet({"type":"ping"})
        rt.hardware.driver = driver
        jpeg = scene([0.,-.02,.3],[.038,-.02])
        with patch.object(rt.hardware,"dispatch_step") as dispatch:
            for i in range(15):
                at = driver._feedback_at = time.monotonic()
                rt._tick_count = i
                arm = rt._arm_observation()["robot"]
                rt.models.vision_sync.record(i,at,arm,np.eye(3),ActionCommand())
                await rt.read_table(jpeg,at,"opencv")
                if i == 2:
                    await self.call("transfer/observe",dict(action="start",target="blue_cube"))
            result = await self.call("transfer/observe")
            self.assertEqual(result["phase"],"tracking",result)
            self.assertFalse(result["motion_authorized"])
            self.assertGreater(result["last"]["delta_xy"][0],0)
            rt.reset_vision_sync()
            self.assertEqual((await self.call("transfer/observe"))["reason"],"source_reset")
            dispatch.assert_not_called()
