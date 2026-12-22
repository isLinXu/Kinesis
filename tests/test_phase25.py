import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase25"


def read(label):
    return json.loads((DATA/(label+".json")).read_text())


def available(*keys):
    return all(importlib.util.find_spec(key) for key in keys)


class Evidence(unittest.TestCase):
    def test_release(self):
        from benchmarks.check_phase25 import check
        result = check(DATA)
        self.assertEqual(result["geometry"],768)
        self.assertEqual(result["operations"],64)
        self.assertEqual(result["external"],1024)

    def test_isolation(self):
        joint,motion = read("joint"),read("motion")
        self.assertEqual(joint["donors"],motion["donors"])
        self.assertNotIn(read("adaptation")["target"],joint["donors"])
        self.assertNotIn("depth",motion)
        self.assertEqual(joint["depth"]["pairs"],573)

    def test_matched_controls(self):
        joint,control = read("adaptation"),read("motion_only")
        self.assertEqual(joint["test_episodes"],control["test_episodes"])
        for k in joint["scores"]:
            self.assertEqual(joint["scores"][k]["episodes"],control["scores"][k]["episodes"])
            self.assertEqual(len(joint["scores"][k]["individual"]),3)
        self.assertEqual(read("audit")["checked_frames"],100)

    def test_held_out_depth(self):
        report = read("depth")
        self.assertEqual(report["source"]["scene"],"plant")
        self.assertGreater(report["source"]["pairs"],100)
        for mode in ("joint","no_rgb","mismatched","rgb_only"):
            self.assertEqual(report[mode]["depth_mm"]["count"],report["local_mean_mm"]["count"])
            self.assertTrue(np.isfinite(report[mode]["normal_deg"]["mean"]))

    def test_fault_trials(self):
        rows = read("operations")["rows"]
        self.assertEqual(sum(r["success"] for r in rows),40)
        for r in rows:
            if r["success"]:
                self.assertEqual(r["chosen"],r["expected"])
            if r["fault"]=="combo":
                self.assertEqual(r["review"]["retries"],1)
                self.assertEqual(r["review"]["resurveys"],2)
            if r["fault"]=="opaque":
                self.assertEqual(r["steps"],0)

    def test_trigger(self):
        for r in read("fetch")["rows"][512:]:
            self.assertEqual(r["fault"],r["mode"] in ("miss","recover"))
            self.assertEqual(r["retried"],r["mode"]=="recover")
            self.assertEqual(r["success"],r["stable_steps"]>=5 and r["steps"]==50)


class External(unittest.TestCase):
    def test_policy_input(self):
        from benchmarks.fetch_phase25 import observe
        x = np.arange(25,dtype=float)
        obs = {"observation":x,"achieved_goal":np.ones(3),"desired_goal":np.zeros(3)}
        actual = observe(obs,np.array([-1,-2,-3]))
        self.assertNotIn("achieved_goal",actual)
        np.testing.assert_equal(actual["observation"][3:6],[-1,-2,-3])
        self.assertFalse(actual["observation"][11:].any())

    def test_partial_surface(self):
        from benchmarks.fetch_phase25 import localize
        self.assertIsNone(localize(np.full((60,3),.45)))
        u,v = np.mgrid[-5:6,-5:6]
        p = np.stack((u*.004,v*.004,np.full(u.shape,.45)),axis=-1).reshape(-1,3)
        np.testing.assert_allclose(localize(p),[0,0,.425])


@unittest.skipUnless(available("cv2"),"registered RGB-D")
class Calibration(unittest.TestCase):
    def test_one_to_one(self):
        from benchmarks.rgbd_phase25 import associate
        self.assertEqual(associate([1.,1.01,2.],[1.009,2.05]),[(1.01,1.009)])

    def test_metric_depth(self):
        from benchmarks.rgbd_phase25 import project
        z = np.full((480,640),5000,dtype=np.uint16)
        z[:240] = 0
        xyz = project(z)
        self.assertFalse(xyz[:12].any())
        np.testing.assert_equal(xyz[12:,:,2],1.)
        with self.assertRaises(ValueError):
            project(z.astype("u1"))


@unittest.skipUnless(available("torch","scipy","cv2"),"torch policy")
class Learning(unittest.TestCase):
    def test_multiscale(self):
        import torch
        from rua.pyramid import Pyramid
        net = Pyramid()
        x = torch.randint(255,(2,2,96,96,3),dtype=torch.uint8)
        y,z = net(x,torch.ones(2,256),torch.zeros(2,6))
        y.sum().backward()
        for layer in (net.local,net.middle,net.context):
            self.assertGreater(layer[0].weight.grad.abs().sum().item(),0.)
        self.assertEqual(z.shape,(2,119))

    def test_joint_gradient(self):
        import torch
        from rua.pyramid import Pyramid
        net = Pyramid()
        z,n,_ = net.rgbd(torch.ones(1,96,96,3),torch.rand(1,24,24,3))
        (z.mean()+n.mean()).backward()
        for layer in (net.point,net.local,net.context):
            self.assertGreater(layer[0].weight.grad.abs().sum().item(),0.)

    def test_sensor_constraints(self):
        from rua.pyramid import RegisteredSurface
        from benchmarks.rgbd_phase25 import rays
        net = RegisteredSurface()
        rgb = np.full((96,96,3),123,dtype="u1")
        z = np.ones((24,24),dtype="f")
        z[:10] = 0
        r = net.reconstruct(rgb,z,rays())
        self.assertFalse(r["motion_authorized"])
        np.testing.assert_equal(r["xyz"][10:,:,2],1.)
        self.assertFalse(r["filled"][:7].any())
        self.assertEqual(r["candidate_depth_m"].shape,z.shape)
        np.testing.assert_allclose(r["xyz"][r["filled"],2],1.,atol=1e-6)
        self.assertFalse((r["observed"]&r["filled"]).any())
        for bad in (z*0,z*1000,z*np.nan):
            with self.assertRaises(ValueError):
                net.reconstruct(rgb,bad,rays())

    def test_discontinuity_gate(self):
        import torch
        from rua.pyramid import supported_depth
        z = torch.ones(1,24,24)
        z[0,10,10] = 0
        self.assertEqual(int(supported_depth(z,torch.ones_like(z)).sum()),1)
        self.assertFalse(supported_depth(z,torch.full_like(z,1.1)).any())
        z[0,11,10] = 2.
        self.assertFalse(supported_depth(z,torch.ones_like(z)).any())

    def test_zero_shot_ridge(self):
        import torch
        from rua.pyramid import adapt
        w = adapt(torch.empty(0,10),torch.empty(0,6))
        self.assertFalse(w.any())

    def test_prediction(self):
        from rua.pyramid import FewShot
        model = FewShot(1)
        x = np.ones(8)
        y = model.predict(np.full((2,96,96,3),100,dtype="u1"),"pick",x)
        self.assertFalse(y["motion_authorized"])
        self.assertEqual(y["body_delta"].shape,(6,))
        for bad in (True,-1,3):
            with self.assertRaises(ValueError):
                FewShot(bad)
        with self.assertRaises(ValueError):
            model.predict(np.ones((2,96,96,3),dtype="u1"),"test",np.zeros(8))

    def test_weight_guard(self):
        from rua.pyramid import load
        with self.assertRaisesRegex(ValueError,"weight mismatch"):
            load(DATA,"joint-2501.npz","incorrect")

    @unittest.skipUnless(available("pyarrow"),"training cache")
    def test_support(self):
        import torch
        from benchmarks.adapt_phase25 import support
        with self.assertRaisesRegex(ValueError,"overlapping"):
            support(torch.tensor([0,1]),torch.tensor([9,9]),1)

    @unittest.skipUnless(available("pyarrow"),"training cache")
    def test_hidden(self):
        import torch
        from benchmarks.train_phase25 import sparse
        x = torch.ones(2,24,24,3)
        x[:,0] = 0.
        partial,hidden = sparse(x,torch.Generator().manual_seed(1))
        self.assertFalse(hidden[:,0].any())
        self.assertFalse(partial[hidden].any())
        torch.testing.assert_close(partial[~hidden],x[~hidden])

    @unittest.skipUnless(available("mujoco"),"simulation")
    def test_replay(self):
        from rua.visual_pick import experiment
        from rua.episode import replay
        r = experiment(dict(shift=True,seed=252005,prompt="检查红色",action="run",fault="blind"),None)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(r["episode"]["physics_version"],20)
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
        r["episode"]["events"][-1]["surface"] = "modified"
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            replay(r["episode"])

    @unittest.skipUnless(available("mujoco"),"simulation")
    def test_flag(self):
        from rua.visual_pick import experiment
        with self.assertRaisesRegex(ValueError,"shift"):
            experiment(dict(shift=1,seed=0),None)
