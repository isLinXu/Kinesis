from pathlib import Path
import importlib.util
import json
import unittest
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase26"


def installed(*names):
    return all(importlib.util.find_spec(n) is not None for n in names)


class Phase26(unittest.TestCase):
    def test_release(self):
        from benchmarks.check_phase26 import check
        check(DATA)

    def test_causal(self):
        from rua.sync_demo import align
        a = align([10,30,60],[12,31,64],[10,30,62],[9,11,13,14,30,31,65],
                  max_skew_ns=3,max_age_ns=5)
        self.assertEqual(a.tolist(),[[0,0,0,2],[1,1,1,5]])
        self.assertFalse(len(align([1],[1],[1],[100],max_age_ns=10)))

    def test_bad_clock(self):
        from rua.sync_demo import align
        for clock in ([1,1],[3,2],[-1],[.3],[]):
            with self.assertRaises(ValueError):
                align(clock,[1],[1],[1])

    @unittest.skipUnless(installed("scipy"),"scipy")
    def test_tool_frame(self):
        from scipy.spatial.transform import Rotation
        from rua.action_space import encode,decode
        a,b = Rotation.from_euler("xyz",[[1.,-.8,2.],[.4,.1,-3.]]).as_matrix()
        delta = [.02,-.01,.01]
        cmd = encode(a,delta,b,-1)
        p,R = decode(cmd,a,"panda")
        np.testing.assert_allclose(p,[*delta,-1])
        np.testing.assert_allclose(R,b)
        with self.assertRaises(ValueError):
            decode(cmd,a,"fetch")
        np.testing.assert_allclose(decode([.05,0,0,0,0,0,1],np.eye(3),"fetch"),[1,0,0,1])

    @unittest.skipUnless(installed("scipy"),"scipy")
    def test_invalid(self):
        from rua.action_space import decode
        for cmd in ([0]*6,[0]*6+[2],[np.nan]*7,[.2]+[0]*6):
            with self.assertRaises(ValueError):
                decode(cmd,np.eye(3),"panda")
        with self.assertRaises(ValueError):
            decode(np.zeros(7),-np.eye(3),"panda")

    @unittest.skipUnless(installed("torch"),"torch")
    def test_hidden_depth(self):
        from rua.ray_depth import patches
        z = np.ones((8,8),"f")
        def patch():
            return patches(np.zeros((8,8,3),"u1"),z,np.array([4]),np.array([4]),False)
        x = patch()[0]
        z[4,4] = 100
        np.testing.assert_array_equal(x,patch()[0])
        z.fill(0)
        self.assertFalse(patch()[2][0])

    @unittest.skipUnless(installed("torch"),"torch")
    def test_rays(self):
        from rua.ray_depth import project
        p,b = project([[2,0]],np.array([2]),np.array([.1]),np.diag([2,2,1]))
        np.testing.assert_allclose(p,[[2,0,2]])
        self.assertAlmostEqual(b[0,0,2],.01)
        with self.assertRaises(ValueError):
            project([[2,0]],np.array([2]),np.array([.1]),np.zeros((3,3)))

    @unittest.skipUnless(installed("torch","scipy"),"ML")
    def test_weights(self):
        import torch
        from rua.ray_depth import RayDepth,estimate
        from rua.shared_decoder import infer
        bundle = torch.load(DATA/"decoder.pt",weights_only=True,map_location="cpu")
        for robot in bundle["names"]:
            m,a = infer(bundle,robot,torch.zeros(2,944))
            self.assertEqual(m.shape,(2,6))
            self.assertEqual(a.shape,(2,7))
            self.assertTrue(torch.isfinite(a).all())
        with self.assertRaises(ValueError):
            infer(bundle,"other",torch.zeros(2,944))
        net = RayDepth()
        net.load_state_dict(torch.load(DATA/"rays.pt",weights_only=True))
        q = json.loads((DATA/"depth.json").read_text())["static"]["q"]
        for d in (1,0):
            p,r,ok = estimate(net,np.zeros((8,8,3),"u1"),np.full((8,8),d,"f"),[[4,4]],False,q)
            self.assertEqual(bool(ok[0]),bool(d))
            self.assertEqual(bool(np.isfinite(r[0])),bool(d))

    @unittest.skipUnless(installed("torch","mujoco","scipy","cv2"),"physics")
    def test_unstable(self):
        from rua.consensus_task import stable,Blocked
        read = iter([np.ones((8,8))*v for v in (1.,1.1,1.2)]).__next__
        with self.assertRaisesRegex(Blocked,"depth_unstable"):
            stable(read)
        self.assertEqual(stable(lambda:np.ones((8,8))),2)

    @unittest.skipUnless(installed("google_crc32c","google"),"CRC")
    def test_corrupt(self):
        import io
        from benchmarks.taco_records import checked
        with self.assertRaisesRegex(ValueError,"checksum"):
            checked(io.BytesIO(bytes(4)),b"header")

    @unittest.skipUnless(installed("torch","mujoco","scipy","cv2"),"physics")
    def test_replay(self):
        from rua.episode import replay
        data = json.loads((DATA/"ui/visual.json").read_text())
        self.assertTrue(replay(data)["visual"]["verified"])
        data["events"][-1]["surface"] = "bad"
        with self.assertRaises(ValueError):
            replay(data)

    def test_cache_integrity(self):
        from benchmarks.demo_cache26 import digest,episode
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            cache = Path(tmp)
            path = cache/"train-1.npz"
            np.savez(path,step=np.arange(3))
            row = dict(keep=True,key="train-1",split="train",sha256=digest(path))
            with episode(cache,row) as a:
                self.assertEqual(a["step"].tolist(),[0,1,2])
            path.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"checksum"):
                episode(cache,row)

    @unittest.skipUnless(installed("cv2","google"),"TACO reader")
    def test_terminal(self):
        import cv2
        from benchmarks.taco_records import unpack
        row = {"steps/is_first":[1,0,0,0],"steps/is_last":[0,0,1,1],"steps/is_terminal":[0,0,1,1]}
        obs = "steps/observation/"
        row[obs+"natural_language_instruction"] = [b"open"]*4
        row[obs+"robot_obs"] = np.zeros((4,15))
        for key in ("actions","rel_actions_world","rel_actions_gripper"):
            row["steps/action/"+key] = np.zeros((4,7))
        for view,h,w in (("static",150,200),("gripper",84,84)):
            row[obs+"depth_"+view] = np.ones((4,h,w))
            row[obs+"rgb_"+view] = [cv2.imencode(".png",np.zeros((h,w,3),"u1"))[1].tobytes()]*4
        self.assertTrue(all(len(a)==3 for a in unpack(row).values()))
        row["steps/is_last"] = [0,1,0,1]
        with self.assertRaisesRegex(ValueError,"boundaries"):
            unpack(row)
