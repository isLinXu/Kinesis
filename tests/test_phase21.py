import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/results/phase21"


def report(name):
    return json.loads((ROOT/name).read_text())


class Provenance(unittest.TestCase):
    def test_group_isolation(self):
        sources = report("manifest.json")
        self.assertEqual(len(sources),4)
        self.assertEqual(sum(m["frames"] for m in sources),215186)
        for meta in sources:
            groups = {}
            cursor = 0
            for row in meta["episodes"]:
                self.assertEqual(row["start"],cursor)
                self.assertGreater(row["end"],cursor)
                cursor = row["end"]
                if row["split"]=="unlabeled":
                    self.assertFalse(row["instruction"].strip())
                    continue
                self.assertTrue(row["instruction"].strip())
                self.assertEqual(groups.setdefault(row["group"],row["split"]),row["split"])
            self.assertEqual(cursor,meta["frames"])

    def test_held_out(self):
        scores = report("real.json")
        self.assertEqual(scores["source_sha256"],hashlib.sha256((ROOT/"manifest.json").read_bytes()).hexdigest())
        self.assertEqual(scores["selected"],int(np.argmin(scores["validation_curve"]))+1)
        self.assertLess(scores["test"]["action"],scores["test"]["mean_baseline"])
        self.assertEqual(scores["test"]["frames"],sum(m["frames"] for m in scores["domains"].values()))
        self.assertGreater(scores["unseen_instruction"]["frames"],0)
        checks = report("audit.json")
        self.assertEqual(len(checks),4)
        for audit in checks:
            self.assertEqual(audit["overlap"],0)
            self.assertGreater(audit["boundary_checks"],0)

    def test_recovery_results(self):
        rows = report("report.json")
        self.assertEqual(len(rows),10)
        for r in rows:
            self.assertTrue(r["passed"])
            self.assertEqual(r["expected"],r["reason"])
            self.assertEqual(r["success"],r["review"]["verified"])
            self.assertEqual(r["network_calls"],r["steps"])
            if r["fault"] in ("miss","slip"):
                self.assertEqual(r["review"]["retries"],1)
                self.assertTrue(any(e["task"]=="rescan" for e in r["plan"]))
            if r["occlusion"]=="opaque":
                self.assertEqual(r["steps"],0)
            if r["occlusion"]=="bars":
                self.assertTrue(any(max(o["pixels"][1:])>o["pixels"][0] for o in r["first_view"]["objects"]))


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("av","pyarrow","torch")),"offline training extras")
class CausalData(unittest.TestCase):
    def test_transitive_overlap(self):
        from benchmarks.collect_phase21 import grouped_split
        rows = [dict(start=i,end=i+2,split="train") for i in range(0,40,2)]
        state = np.arange(40)[:,None]
        state[:6,0] = [0,1,1,2,2,3]
        result = grouped_split(rows,state,np.zeros((40,7)))
        self.assertEqual(len(set(r["group"] for r in result[:3])),1)
        self.assertEqual(len(set(r["split"] for r in result[:3])),1)
        self.assertEqual(len(set(r["split"] for r in result)),3)

    def test_chunk_bounds(self):
        from benchmarks.train_phase21 import causal_indices
        prior,target = causal_indices(dict(start=4,end=6))
        np.testing.assert_array_equal(prior,[4,4])
        np.testing.assert_array_equal(target,[[4,5,5],[5,5,5]])

    def test_bad_timestamps(self):
        from benchmarks.collect_phase21 import check
        with self.assertRaises(ValueError):
            check(0,3,0,np.zeros(3),np.arange(3),np.array([0,.1,.3]),10)

    def test_offline_only(self):
        from rua.robot_imitation import OfflinePredictor
        actor = OfflinePredictor(ROOT)
        rgb = np.zeros((2,24,24,3),"u1")
        for name,stats in actor.stats.items():
            x = np.zeros(stats["state_dim"])
            r = actor.predict(name,rgb,"lift the blue block",x)
            self.assertFalse(r["motion_authorized"])
            self.assertEqual(r["action"].shape,(3,7))
            self.assertTrue(np.isfinite(r["action"]).all())
            with self.assertRaises(ValueError):
                actor.predict(name,rgb,"",x)
            with self.assertRaises(ValueError):
                actor.predict(name,rgb,"inspect",x[:-1])


@unittest.skipUnless(importlib.util.find_spec("mujoco"),"requires MuJoCo")
class Volumes(unittest.TestCase):
    def test_volume_conservation(self):
        from rua.volume_world import boxes,geometry
        for family in range(3):
            layers = geometry(family)
            parts = boxes(layers)
            self.assertAlmostEqual(sum(np.prod(b[3:]) for b in parts),
                                   1e-6*sum(row.count("1") for plane in layers for row in plane))
            # Different layer heights can share the same z centre.
            for z,layer in enumerate(layers):
                for y,row in enumerate(layer):
                    for x,value in enumerate(row):
                        point = np.array([x-3.5,4.5-y,z-2.5])*.01
                        covers = sum(np.all(np.abs(point-b[:3])<np.array(b[3:])/2) for b in parts)
                        self.assertEqual(covers,int(value))

    def test_reject_floating_parts(self):
        from rua.volume_world import boxes
        for data in ([],[["111"]*3,["000"]*3,["111"]*3],[["111"]*3]*11,[["101"]*4]*3):
            with self.assertRaises(ValueError):
                boxes(data)

    def test_mask_both_modalities(self):
        from rua.volume_world import VolumeWorld,view,observe
        from rua.visual_pick import Blocked
        env = VolumeWorld(831)
        bgr,z,_ = view(env,0.,"opaque")
        self.assertTrue((z==.45).all() and (bgr==78).all())
        with self.assertRaises(Blocked):
            observe(env,"opaque")
        rows,cloud = observe(env,"bars")
        self.assertEqual(len(rows),3)
        self.assertGreater(np.ptp(cloud[:,5]),.01)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_no_hidden_command_on_blind(self):
        from rua.visual_pick import experiment
        from rua.episode import replay
        r = experiment(dict(seed=835,prompt="检查绿色",volume=True,action="run",occlusion="opaque"),None)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(r["steps"],0)
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
        r["episode"]["events"][-1]["success"] = True
        with self.assertRaises(ValueError):
            replay(r["episode"])

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_high_slip(self):
        from rua.volume_task import Controller
        from rua.visual_pick import Blocked
        c = Controller()
        c.phase,c.elapsed,c.target = 3,1,[0.,0.,.25]
        with self.assertRaisesRegex(Blocked,"high_slip"):
            c.update([0.,0.,.16],False)
