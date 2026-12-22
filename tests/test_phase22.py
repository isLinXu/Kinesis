from pathlib import Path
import hashlib
import importlib.util
import json
import unittest
import numpy as np

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase22"


def load(name):
    return json.loads((DATA/(name+".json")).read_text())


class Measurements(unittest.TestCase):
    def test_paired_reports(self):
        from benchmarks.compare_phase22 import paired
        rows = load("fit")["runs"]
        self.assertEqual(paired(rows,lambda r:r["test"]["action"]),load("comparison")["held_out"])
        with self.assertRaisesRegex(ValueError,"unpaired"):
            paired(rows[:-1],lambda r:0)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            paired([*rows,rows[0]],lambda r:0)

    def test_geometry(self):
        report = load("geometry")
        self.assertEqual(report["objects"],120)
        self.assertEqual(len(set(r["seed"] for r in report["rows"])),40)
        self.assertLess(report["metrics"]["center_mm"]["p95"],2)
        self.assertLess(report["metrics"]["jaw_deg"]["p95"],4)

    def test_same_validation_rule(self):
        fit = load("fit")
        self.assertEqual({(x["seed"],x["transfer"]) for x in fit["runs"]},
                         {(s,t) for s in (22,23) for t in (True,False)})
        for r in fit["runs"]:
            self.assertEqual(r["selected"],int(np.argmin(r["validation"]))+1)
            self.assertEqual(r["test"]["frames"],19228)
            self.assertEqual(r["novel"]["frames"],1620)
        winner = min((r for r in fit["runs"] if r["transfer"]),key=lambda r:min(r["validation"]))
        self.assertEqual(winner["seed"],fit["deployment_seed"])

    def test_target_not_pretrained(self):
        a = load("adapt")
        self.assertEqual(set(a["source_ids"]),{0,2,3,4})
        self.assertEqual(len(set(a["support"])),8)
        source = json.loads((DATA.parent/"phase21/manifest.json").read_text())[1]
        self.assertEqual(source["name"],a["target"])
        self.assertTrue(set(a["support"])<={r["id"] for r in source["episodes"] if r["split"]=="train"})
        self.assertTrue(all(r["frames"]==755 for r in a["runs"]))

    def test_matching_checkpoint(self):
        audit = load("audit")
        self.assertEqual(audit["checkpoint"],hashlib.sha256((DATA/"shared.npz").read_bytes()).hexdigest())
        self.assertEqual(audit["checkpoint"],load("report")["model"])
        self.assertEqual(sum(r["boundaries"] for r in audit["domains"].values()),464)

    def test_episodes(self):
        rows = load("report")["rows"]
        self.assertEqual(len(rows),10)
        for r in rows:
            self.assertTrue(r["passed"],r["seed"])
            self.assertEqual(r["steps"],r["proposals"])
            self.assertEqual(r["expected"],r["reason"])
            self.assertEqual(r["review"]["verified"],r["success"])
            self.assertLessEqual(r["accepted"],r["proposals"])
            if r["visibility"]=="transient":
                self.assertTrue(any(e["task"]=="change_view" for e in r["plan"]))
            if r["fault"] in ("miss","slip"):
                self.assertEqual(r["review"]["retries"],1)


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
class Policy(unittest.TestCase):
    def test_missing_depth(self):
        from rua.unified_vla import geometry
        self.assertEqual(geometry(None)[0],0)
        cloud = np.arange(30).reshape(10,3)*.001
        self.assertEqual(geometry(cloud)[0],1)
        np.testing.assert_allclose(geometry(cloud),geometry(cloud[::-1]))
        with self.assertRaises(ValueError):
            geometry(np.full((10,3),np.nan))

    def test_shared_decoder(self):
        from rua.unified_vla import Inference
        actor = Inference()
        self.assertEqual(actor.model.action.out_features,22)
        frames = np.zeros((2,24,24,3),"u1")
        for k,stats in actor.stats.items():
            if k=="panda_sim":
                continue
            state = np.zeros(stats["dim"])
            r = actor.predict(k,frames,"pick up a plate",state)
            self.assertFalse(r["motion_authorized"])
            self.assertEqual(r["action"].shape,(3,7))
            with self.assertRaises(ValueError):
                actor.predict(k,frames,"pick up a plate",state,points=np.zeros((30,3)))

    def test_invalid_proprio(self):
        from rua.unified_vla import Inference
        actor = Inference()
        for state in (np.zeros(12),np.full(11,np.nan)):
            with self.assertRaises(ValueError):
                actor.predict("panda_sim",np.zeros((64,76,3),"u1"),"inspect red",state)


@unittest.skipUnless(all(importlib.util.find_spec(k) for k in ("torch","mujoco","scipy")),"simulation")
class Transfer(unittest.TestCase):
    def test_pose_validation(self):
        from rua.pose_world import TiltedWorld
        for angles in ([13,0,0],[0,-13,10],[0,0,181],[True,0,0],[0,0],[0,np.nan,0]):
            with self.assertRaises(ValueError):
                TiltedWorld(921,{"red":angles})

    def test_orthogonal_basis(self):
        from rua.pose_world import TiltedWorld,reconstruct
        rows,_,_ = reconstruct(TiltedWorld(931,{"red":[9,7,163]}),"bars")
        rot = np.array(rows["red"]["pose"]["rotation"])
        np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(rot),1.,places=5)
        self.assertLess(rot[2,2],-.96)

    def test_invalid_proposal(self):
        from rua.transfer_task import constrain
        from rua.visual_pick import Blocked
        step = np.array([.014,0.,0.])
        with self.assertRaises(Blocked):
            constrain(step,np.full(3,np.nan),.014)
        value,accepted = constrain(step,-step,.014)
        self.assertFalse(accepted)
        np.testing.assert_array_equal(value,step)
        move,accepted = constrain(step,2*step,.014)
        self.assertTrue(accepted)
        self.assertLessEqual(np.linalg.norm(move),.014001)

    def test_replay_identity(self):
        from rua.visual_pick import experiment
        from rua.episode import replay
        r = experiment(dict(unified=True,seed=921,prompt="检查红色",action="run",fault="blind"),None)
        self.assertEqual(r["steps"],8)
        self.assertFalse(r["motion_authorized"])
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
        r["episode"]["events"][-1]["checkpoint"] = "invalid"
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            replay(r["episode"])
