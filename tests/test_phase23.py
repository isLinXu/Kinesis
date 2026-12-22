from pathlib import Path
import hashlib
import importlib.util
import json
import unittest
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase23"


def read(name):
    return json.loads((DATA/(name+".json")).read_text())


class Evidence(unittest.TestCase):
    def test_integrity(self):
        meta = read("policy")
        self.assertEqual(len(meta["weights"]),4)
        for file,digest in meta["weights"].items():
            self.assertEqual(hashlib.sha256((DATA/file).read_bytes()).hexdigest(),digest)
        self.assertEqual(hashlib.sha256((DATA/"policy.json").read_bytes()).hexdigest(),read("audit")["checkpoint"])

    def test_validation(self):
        fit = read("fit")
        for name,cfg in read("policy")["domains"].items():
            self.assertAlmostEqual(sum(cfg["mix"]),1.)
            self.assertAlmostEqual(sum(cfg["mix"][::2]),fit["transfer_weight"][name])
            if name=="panda_sim":
                continue
            rows = fit["validation"][name]
            for key in ("action","chunk","xyz_mm","angle_deg"):
                self.assertLessEqual(rows["routed"][key],rows["control"][key]+1e-5)

    def test_coverage(self):
        audit = read("audit")["domains"]
        audit.pop("panda_sim")
        self.assertEqual(sum(v["boundaries"] for v in audit.values()),464)
        self.assertEqual(sum(v["measured"]["frames"] for v in audit.values()),18522)
        self.assertEqual(read("fit")["test"]["novel"]["routed"]["frames"],1620)

    def test_episode_comparison(self):
        paired = read("paired")
        self.assertEqual(paired["checkpoint"],read("audit")["checkpoint"])
        for key,n in (("all",232),("novel",13)):
            self.assertEqual(paired[key]["episodes"],n)
            for method in ("mixed","routed","no_image"):
                estimate = paired[key][method]
                self.assertAlmostEqual(estimate["action"],read("fit")["test"][key][method]["action"],places=6)
                self.assertLessEqual(estimate["wins"],n)

    def test_loaded_speed(self):
        events = read("ui/visual")["events"]
        elapsed = peak = 0
        for event in events:
            if event.get("phase")!="carry":
                elapsed = 0
                continue
            elapsed += 1
            delta = [event["command"][k] for k in ("dx","dy","dz")]
            self.assertLessEqual(np.linalg.norm(delta),.008001+.001*min(6,max(0,elapsed-10)))
            peak = max(peak,np.linalg.norm(delta))
        self.assertGreater(peak,.008)

    def test_stress(self):
        before = read("before_limit")
        after = read("sweep")
        self.assertEqual([r["seed"] for r in after],list(range(23000,23048)))
        self.assertEqual(len(before),24)
        for a,b in zip(before,after):
            for k in ("seed","poses","fault","prompt","occlusion","checkpoint"):
                self.assertEqual(a[k],b[k])
            if a["reason"]=="lost_grip":
                self.assertTrue(b["success"])
        limited = read("constant_limit")
        self.assertEqual(len(limited),36)
        for a,b in zip(limited,after):
            self.assertEqual(a["poses"],b["poses"])
            if a["reason"]=="stalled_policy":
                self.assertNotEqual(b["reason"],"stalled_policy")
        for row in after:
            self.assertEqual(row["success"],row["review"]["verified"])
            self.assertEqual(row["reason"]=="verified",row["success"])

    def test_scenarios(self):
        rows = read("report")
        self.assertEqual({r["seed"] for r in rows},set(range(1021,1033)))
        self.assertEqual(sum(r["success"] for r in rows),9)
        for r in rows:
            self.assertTrue(r["passed"])
            self.assertEqual(r["review"]["verified"],r["success"])
            self.assertEqual(r["checkpoint"],read("audit")["checkpoint"])
            if r["fault"]=="turn":
                self.assertGreater(r["review"]["reoriented"],0)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","mujoco","scipy")),"simulation")
class Alignment(unittest.TestCase):
    def test_tool_frame_wrap(self):
        from scipy.spatial.transform import Rotation
        from rua.aligned_vla import relative
        a,b = Rotation.from_euler("z",[[179],[-179]],degrees=True).as_matrix()
        x = np.array([[.04,0,0]])
        delta = relative(x*0,a[None],x@a.T,b[None])
        np.testing.assert_allclose(delta,[[.04,0,0,0,0,np.deg2rad(2)]],atol=1e-6)

    def test_episode_gap(self):
        from rua.aligned_vla import target
        _,mask = target(np.zeros((5,3)),np.tile(np.eye(3),(5,1,1)),np.array([1,2,1,1,1]),2)
        self.assertEqual(mask.tolist(),[False,False,True,False,False])

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"training data")
    def test_missing_transform(self):
        from benchmarks.train_phase23 import measured
        x = np.zeros((6,24))
        x[:,8:] = np.eye(4).ravel()
        x[2,8:] = 0
        (_,mask),count = measured("austin_buds_dataset",x,np.zeros(6),10)
        self.assertEqual(count,1)
        self.assertEqual(mask.tolist(),[False,False,False,True,False,False])
        x[0,8] = -1.
        with self.assertRaises(ValueError):
            measured("austin_buds_dataset",x,np.zeros(6),10)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"training data")
    def test_transfer_veto(self):
        import torch
        from benchmarks.train_phase23 import select
        y = torch.zeros(2,27)
        x = y.clone()
        x[:,:21] = 1.
        data = [None]*10
        data[4],data[8],data[9] = y[:,:21].reshape(2,3,7),y[:,21:],torch.ones(2,dtype=torch.bool)
        self.assertEqual(select(data,torch.arange(2),x,y),1.)
        wrong = y.clone()
        wrong[:,26] = .1
        self.assertEqual(select(data,torch.arange(2),x,wrong),0.)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"training data")
    def test_static_preference(self):
        from benchmarks.audit_phase23 import rotation_gain
        p = np.ones((4,6))*.01
        self.assertEqual(rotation_gain(p,p*0),0.)
        self.assertEqual(rotation_gain(p,p*.5),.5)

    def test_offline(self):
        from rua.aligned_vla import CalibratedPredictor
        net = CalibratedPredictor()
        for name,gain in net.gains.items():
            x = net.config["domains"][name]
            frames = np.full((2,24,24,3),128,dtype="u1")
            out = net.predict(name,frames,"pick",np.zeros(x["dim"]))
            self.assertFalse(out["motion_authorized"])
            self.assertEqual(out["action"].shape,(3,7))
            np.testing.assert_allclose(out["body_delta"][3:],out["raw_delta"][3:]*gain)
            with self.assertRaises(ValueError):
                net.predict(name,frames[0],"pick",np.zeros(x["dim"]))

    def test_reference_binding(self):
        from rua.aligned_task import resolve
        from rua.visual_pick import Blocked
        rows = {"green":{"xy":[0,0]},"blue":{"xy":[-.1,0]},"red":{"xy":[.2,0]}}
        self.assertIn("blue",resolve("Check leftmost",rows))
        self.assertIn("green",resolve("查验中间",rows))
        rows["blue"]["xy"][0] = .02
        with self.assertRaises(Blocked):
            resolve("Check middle",rows)
        for q in ("不要检查红色","skip green","inspect red leftmost","check middle rightmost"):
            with self.assertRaises(ValueError):
                resolve(q,rows)

    def test_dynamic_conflict(self):
        from rua.aligned_task import AlignedSession
        from rua.visual_pick import Blocked
        session = object.__new__(AlignedSession)
        session.parse_tasks("check leftmost + check red")
        session.look = lambda _: {k:{"xy":[i*.2,0]} for i,k in enumerate(("red","green","blue"))}
        with self.assertRaisesRegex(Blocked,"grounding_conflict"):
            next(session.schedule())

    def test_transition(self):
        from scipy.spatial.transform import Rotation
        from rua.aligned_task import loaded_transition
        goal = Rotation.from_rotvec([.2,0,0]).as_matrix()
        for tick,angle,speed in ((0,0.,.008),(5,.1,.008),(10,.2,.008),(13,.2,.011),(20,.2,.014)):
            r,v = loaded_transition(np.eye(3),goal,tick)
            self.assertAlmostEqual(Rotation.from_matrix(r).magnitude(),angle)
            self.assertAlmostEqual(v,speed)

    def test_wrist(self):
        from scipy.spatial.transform import Rotation
        from rua.aligned_task import wrist
        from rua.visual_pick import Blocked
        ref = Rotation.from_rotvec([.2,0,0]).as_matrix()
        self.assertFalse(wrist(ref,np.eye(3),np.array([-.1,0,0]))[1])
        r,used = wrist(ref,np.eye(3),np.array([1.,1.,1.]))
        self.assertTrue(used)
        self.assertLessEqual(Rotation.from_matrix(ref.T@r).magnitude(),.025001)
        with self.assertRaises(Blocked):
            wrist(ref,np.eye(3),np.full(3,np.nan))

    def test_replay(self):
        from rua.visual_pick import experiment
        from rua.episode import replay
        r = experiment(dict(aligned=True,seed=1027,prompt="检查红色",action="run",fault="blind"),None)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(r["reason"],"vision_lost")
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
        r["episode"]["events"][-1]["checkpoint"] = "other"
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            replay(r["episode"])
