"""Image-only pose, paired memory, held-out physics, and read-only camera integration."""
import importlib.util
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import cv2
import numpy as np

from rua.grasp_memory import GraspMemory, LOW, HIGH
from rua.rgbd import locate
from rua.real_cameras import RealCameraManager, _RealSenseWorker
from rua.ws_server import RUAWebServer

K = np.array([[420.,0,120],[0,420.,90],[0,0,1.]])


def tilted():
    bgr = np.zeros((180,240,3), np.uint8)
    rot = cv2.Rodrigues(np.array([.18, -.24, .52]))[0] @ np.diag([1., -1., -1.])
    v,u = np.indices(bgr.shape[:2])
    rays = np.stack([u,v,np.ones_like(u)], -1) @ np.linalg.inv(K).T
    center = np.array([.04,.01,.46])
    depth = (center @ rot[:,2])/(rays @ rot[:,2])
    coords = (depth[...,None]*rays-center) @ rot
    bgr[(abs(coords[:,:,0]) < .038) & (abs(coords[:,:,1]) < .019)] = (240,75,20)
    return bgr, depth, rot, center


class Perception(unittest.TestCase):
    def test_tilt_and_depth(self):
        bgr, depth, rot, center = tilted()
        depth[::13] = np.nan
        p = locate(bgr,depth,K,.025)
        face = np.array(p["camera_from_face"])
        np.testing.assert_allclose(face[:3,3], center, atol=.001)
        np.testing.assert_allclose(face[:3,:3], rot, atol=.018)
        np.testing.assert_allclose(p["size_m"], [.076,.038], atol=.002)
        self.assertAlmostEqual(np.linalg.det(face[:3,:3]), 1.)

    def test_refusals(self):
        bgr, z, *_ = tilted()
        self.assertEqual(locate(bgr,z,K,.121)["status"],"stale")
        self.assertEqual(locate(bgr,z*0,K,.01)["status"],"depth_dropout")
        self.assertEqual(locate(bgr*0,z,K,.01)["status"],"missing")
        with self.assertRaises(ValueError):
            locate(bgr,z[:-1],K,.01)
        bgr[:20,:20] = (240,75,20)
        self.assertEqual(locate(bgr,z,K,.01)["status"],"ambiguous")

    def test_frame_pair(self):
        cam = RealCameraManager()
        self.assertEqual(cam.inspect_rgbd("exo")["status"],"no_rgbd")
        bgr,z,*_ = tilted()
        cam.slots["exo"]["mode"] = "realsense"
        worker = object.__new__(_RealSenseWorker)
        worker._lock = threading.Lock()
        worker.serial = "sample"
        worker._connected = True
        worker._rgbd = (bgr,z,K,time.monotonic(),np.zeros(5))
        cam._workers["exo"] = worker
        face = cam.inspect_rgbd("exo")
        self.assertEqual(face["status"],"observed")
        self.assertEqual(face["device"],"realsense:sample")
        worker._rgbd = (bgr,z,K,time.monotonic()-1,None)
        self.assertEqual(cam.inspect_rgbd("exo")["status"],"stale")


class ReadOnly(unittest.IsolatedAsyncioTestCase):
    async def test_route(self):
        api = object.__new__(RUAWebServer)
        api.runtime = SimpleNamespace(cameras=RealCameraManager())
        api._send_http = AsyncMock()
        await api._handle_api(None, "GET", "/v1/vision/rgbd", b"")
        raw = json.loads(api._send_http.await_args.args[3])
        self.assertFalse(raw["motion_authorized"])
        self.assertEqual(raw["status"],"no_rgbd")


def memory():
    bank = GraspMemory()
    for i in range(4):
        bank.add(i,.046,"slip","placed")
    return bank


class Learning(unittest.TestCase):
    def test_minimum_support_and_reload(self):
        bank = memory()
        self.assertEqual(bank(.046),HIGH)
        self.assertEqual(bank(.028),LOW)
        self.assertEqual(bank.after_slip(LOW),HIGH)
        self.assertIsNone(bank.after_slip(HIGH))
        rows = list(bank.rows.values())
        self.assertEqual(GraspMemory(rows[:2])(.046),LOW)
        self.assertEqual(GraspMemory(json.loads(json.dumps(rows)))(.046),HIGH)
        with self.assertRaises(ValueError):
            bank.add(0,.046,"placed","placed")
        bank.add(8,.046,"miss","placed")
        self.assertEqual(bank(.046),LOW)


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "Optional MuJoCo engine")
class Contact(unittest.TestCase):
    def test_pair(self):
        from rua.contact_lab import run
        from benchmarks.run_phase6 import evaluate
        low, high = run(1,lambda _:LOW), run(1,lambda _:HIGH)
        self.assertEqual(low["reason"],"slip")
        self.assertEqual(high["reason"],"placed")
        self.assertGreater(high["bilateral_ms"], 500)
        self.assertGreater(high["high_m"],.09)
        self.assertFalse(high["table_collision"])
        self.assertLess(high["xy_error_mm"],1.)
        bank = GraspMemory()
        bank.learn(low,high)
        with self.assertRaises(ValueError):
            evaluate(bank,[1])
        with self.assertRaises(ValueError):
            bank.learn(low,dict(high,source="physical"))

    def test_retry_in_same_world(self):
        from rua.contact_lab import run
        r = run(200,memory(),reverse=True,recover=True)
        self.assertEqual(r["retries"],1)
        self.assertTrue(r["success"])
        self.assertEqual(r["retry_observation"]["status"],"observed")
        times = [s["t"] for s in r["trace"]]
        self.assertTrue(all(a < b for a,b in zip(times,times[1:])))

    def test_no_action_on_bad_image(self):
        from rua.contact_lab import run
        for args in (dict(hide=True),dict(delay_ms=260)):
            result = run(9,lambda _:self.fail("called controller"),**args)
            self.assertEqual(result["trace"],[])
            self.assertFalse(result["motion_authorized"])
