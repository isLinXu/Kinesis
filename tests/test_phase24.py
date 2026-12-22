from pathlib import Path
import importlib.util
import json
import unittest
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase24"


def read(name):
    return json.loads((DATA/(name+".json")).read_text())


class Evidence(unittest.TestCase):
    def test_audit(self):
        from benchmarks.check_phase24 import check
        self.assertEqual(check(DATA),dict(weights=48,episodes=232,objects=768,scenarios=64,successes=40))

    def test_two_views(self):
        views = read("cameras")["views"]
        self.assertEqual(len(views),8)
        self.assertEqual(sum(v["count"] for v in views),2*215186)
        for left,right in zip(views[::2],views[1::2]):
            self.assertNotEqual(left["video"],right["video"])
            self.assertEqual(left["count"],right["count"])

    def test_complete_pairs(self):
        cfg = read("models")
        for name,item in cfg["domains"].items():
            self.assertEqual(item["support"],4096)
            for seed in (2401,2402,2403):
                rows = [r for r in cfg["runs"] if r["seed"]==seed and r["source"]==name]
                self.assertEqual(sorted(r["arm"] for r in rows),["coarse","donor","permuted","target"])

    def test_appearance(self):
        groups = read("appearance")
        self.assertEqual(sum(r["group"]=="far" for r in groups["episodes"]),60)
        self.assertEqual(sum(r["fused"]["frames"] for r in groups["aggregate"].values()),18522)
        for row in groups["aggregate"].values():
            self.assertEqual(row["no_external"]["frames"],row["no_wrist"]["frames"])

    def test_shadow_counts(self):
        logs = read("shadow")
        self.assertEqual(len(logs),4)
        for v in logs.values():
            self.assertEqual(sum(v["counts"].values()),v["frames"])
            self.assertEqual(v["counts"]["lost"],1)
            self.assertGreaterEqual(v["counts"]["warming"],2)
            self.assertGreater(v["valid"],0)

    def test_recovery(self):
        rows = read("operations")["rows"]
        self.assertEqual(sum(r["case"]=="combo" for r in rows),8)
        for r in rows:
            if r["case"]=="combo":
                self.assertEqual(r["review"]["retries"],1)
                self.assertGreaterEqual(r["review"]["resurveys"],1)
                self.assertGreaterEqual(r["review"]["reoriented"],1)
            if r["case"]=="opaque":
                self.assertEqual(r["steps"],0)
            if r["success"]:
                self.assertEqual(r["chosen"],r["expected_colors"])
                self.assertTrue(r["review"]["settled"])


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","scipy","cv2")),"vision policy")
class Detail(unittest.TestCase):
    def test_detail(self):
        from rua.detail import patches
        rgb = np.zeros((96,96,3),dtype="u1")
        rgb[::2] = 255
        self.assertGreater(patches(rgb)[:,:,3].mean(),patches(rgb,True)[:,:,3].mean())
        for x in [rgb[:24],rgb.astype("f")]:
            with self.assertRaises(ValueError):
                patches(x)

    def test_blending(self):
        from rua.detail_policy import blend
        x,y = np.zeros(13),np.ones(13)
        z = blend(x,y,[1,.25,0])
        np.testing.assert_equal(z,np.r_[np.ones(3),np.full(3,.25),np.zeros(7)])
        self.assertFalse(x.any())
        for bad in ([1,2,3],[0],[0,np.nan,0]):
            with self.assertRaises(ValueError):
                blend(x,y,bad)

    def test_load_integrity(self):
        from rua.detail_policy import load_model
        with self.assertRaisesRegex(ValueError,"weight mismatch"):
            load_model(DATA/"0-2401-target.npz","wrong")

    def test_shadow_discontinuity(self):
        from rua.detail_policy import Shadow
        model = Shadow("droid_100")
        rgb = np.full((2,96,96,3),100,dtype="u1")
        def observe(i):
            out = model.observe(i/15,rgb,rgb[:,::4,::4],"place object",np.ones(7))
            self.assertFalse(out["motion_authorized"])
            if out["status"]!="forecast":
                self.assertNotIn("action",out)
            return out["status"]
        self.assertEqual([observe(i) for i in (0,1,1,2,4,5,6)],
                         ["warming","forecast","stale","warming","lost","warming","forecast"])
        model.reset()
        self.assertEqual(observe(0),"warming")

    def test_missing_state(self):
        from rua.detail_policy import Shadow
        model = Shadow("austin_buds_dataset")
        out = model.observe(0,None,None,"pick",np.zeros(24))
        self.assertEqual(out["status"],"lost")
        out = model.observe(.2,1,1,"pick",np.r_[np.ones(8),np.zeros(16)])
        self.assertEqual(out["status"],"invalid_state")

    def test_surface_invariance(self):
        from rua.surface_policy import SurfaceCheck
        net = SurfaceCheck()
        x = np.random.default_rng(24).uniform(-.03,.03,(200,3))
        np.testing.assert_allclose(net.predict(x),net.predict(x[::-1]+.05),atol=2e-5)

    def test_surface_rejection(self):
        from rua.surface_policy import SurfaceCheck,check_angles
        from rua.visual_pick import Blocked
        with self.assertRaises(Blocked):
            check_angles(np.zeros(5),np.eye(3))
        net = SurfaceCheck()
        for x in (np.zeros((2,3)),np.full((90,3),np.nan)):
            with self.assertRaises(Blocked):
                net.predict(x)

    def test_jaw_symmetry(self):
        from rua.surface_policy import check_angles
        raw = np.array([-1.,0.,0.,0.,1.])
        for sign in (-1.,1.):
            val = check_angles(raw,np.diag([-sign,sign,-1.]))
            self.assertAlmostEqual(val["jaw_deg"],0.)
            self.assertAlmostEqual(val["normal_deg"],0.)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","cv2","mujoco","scipy")),"sim")
class Simulation(unittest.TestCase):
    def test_misalignment(self):
        from rua.detail_task import verify_surface
        from rua.visual_pick import Blocked
        class WrongAxis:
            def predict(self,_):
                return np.array([1.,0.,0.,0.,1.])
        with self.assertRaisesRegex(Blocked,"surface_disagreement"):
            verify_surface(WrongAxis(),{"pose":{"rotation":np.diag([1.,-1.,-1.])}},None)

    def test_replay_integrity(self):
        from rua.visual_pick import experiment
        from rua.episode import replay
        r = experiment(dict(detail=True,action="run",prompt="检查红色",seed=242005,fault="blind"),None)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(r["episode"]["physics_version"],19)
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
        r["episode"]["events"][-1]["surface"] = "changed"
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            replay(r["episode"])

    def test_flags(self):
        from rua.visual_pick import experiment
        with self.assertRaisesRegex(ValueError,"detail"):
            experiment(dict(seed=0,detail=1),None)
        with self.assertRaisesRegex(ValueError,"poses"):
            experiment(dict(seed=0,detail=True,volumes={}),None)
