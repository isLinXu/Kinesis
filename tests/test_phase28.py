import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from rua.capture_review import inspect

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase28"
ML = unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","scipy")),"ML")


def profile():
    return json.loads((DATA/"example.json").read_text())


class Phase28(unittest.TestCase):
    def test_protocol(self):
        from benchmarks.check_phase28 import check
        check(DATA)

    def test_readonly(self):
        r = inspect(DATA/"sample.npz",profile())
        self.assertTrue(r["quality_passed"])
        self.assertFalse(r["motion_authorized"])
        self.assertTrue(r["requires_site_review"])
        self.assertEqual(r["source"],"synthetic")

    def test_reject(self):
        for setting in (dict(min_coverage=.95),dict(min_frames=200),dict(max_gap_ns=40000000),
                        dict(action_bounds=[[-.001,.001]]*7)):
            result = inspect(DATA/"sample.npz",dict(profile(),**setting))
            self.assertFalse(result["quality_passed"] or result["motion_authorized"])

    def test_identity(self):
        for setting in (dict(sha256="wrong"),dict(robot="other"),dict(K=[]),
                        dict(min_depth=0),dict(state_bounds=[[0,1]])):
            with self.assertRaises(ValueError):
                inspect(DATA/"sample.npz",dict(profile(),**setting))

    def test_timestamp_tamper(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"bad.npz"
            with np.load(DATA/"sample.npz") as a:
                data = dict(a)
            data["host_ns"][2,1] += 100
            np.savez(p,**data)
            with self.assertRaisesRegex(ValueError,"timestamp"):
                inspect(p,dict(profile(),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))

    @ML
    def test_risk(self):
        import torch
        from rua.tail_depth import Guard
        from rua.ray_depth import RayDepth
        net = RayDepth()
        net.load_state_dict(torch.load(DATA.parent/"phase26/rays.pt",weights_only=True))
        spec = json.loads((DATA.parent/"phase27/sensor.json").read_text())["static"]["adapter"]
        g = Guard(DATA/"guard.pt")
        rgb = np.zeros((10,10,3),"u1")
        z = np.ones((10,10),"f")
        def point():
            return g.estimate(net,spec,rgb,z,[[5,5]],"static")
        a = point()
        z[5,5] = 100
        np.testing.assert_array_equal(a[1],point()[1])
        z.fill(0)
        p,r,ok = point()
        self.assertTrue(np.isnan(p[0]) and r[0]==1 and not ok[0])

    @ML
    def test_servo(self):
        import torch
        from rua.grasp_servo import policy,camera,decode,fingers
        from scipy.spatial.transform import Rotation
        model = policy()
        model.load_state_dict(torch.load(DATA/"servo.pt",weights_only=True))
        p = np.array([[.025,-.035,.036]])
        rv = np.array([[.12,-.08,.45]])
        uv = camera(p,Rotation.from_rotvec(rv).as_matrix(),0)
        a = decode(model,uv,np.array([2]))
        self.assertLess(np.linalg.norm(p-a[:,:3]),.004)
        self.assertLess(np.linalg.norm(rv-a[:,3:6]),.08)
        f = fingers(a)
        np.testing.assert_allclose(f[:,:3]+f[:,3:6],a[:,:3]*2)
        for fault in (np.nan,1000,-1):
            uv[0,0,0] = fault
            with self.assertRaises(ValueError):
                decode(model,uv,np.array([0]))

    @ML
    def test_reacquisition(self):
        for name in ("mujoco","rapier"):
            rows = json.loads((DATA/(name+".json")).read_text())["rows"]
            examples = {r["mode"]:r for r in rows if r["seed"]==282000}
            lost = examples["stale"]["trace"]
            live = examples["feedback"]["trace"]
            self.assertEqual(lost[0]["markers"],lost[1]["markers"])
            self.assertNotEqual(live[0]["markers"],live[1]["markers"])
            self.assertEqual({step["trial"] for step in examples["miss"]["trace"]},{0,1})

    @ML
    def test_no_target_fit(self):
        import torch
        bundle = torch.load(DATA/"transfer.pt",weights_only=True)
        for r in bundle.values():
            self.assertTrue(torch.all(r["adapters"][0]["weights"]==0))

    @ML
    @unittest.skipUnless(importlib.util.find_spec("cv2"),"opencv")
    def test_markers(self):
        from rua.grasp_servo import landmarks,PALETTE
        rgb = np.zeros((480,640,3),"u1")
        z = np.full((480,640),.42,"f")
        for c,(u,v) in zip(PALETTE,[(296,226),(344,226),(344,254),(296,254)]):
            rgb[v-2:v+3,u-2:u+3] = c
        self.assertEqual(landmarks(rgb,z).shape,(4,3))
        z[224:229,294:299] = 0
        with self.assertRaisesRegex(ValueError,"depth"):
            landmarks(rgb,z)
        rgb[10:15,10:15] = PALETTE[0]
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            landmarks(rgb,z)
