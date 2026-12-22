"""RGB-D decisions, prediction calibration, fault controls and independent replay."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from benchmarks.run_phase8 import gate, run
from rua.episode import replay
from rua.transition_bank import TransitionBank, statistics
from rua.visual_pick import VisualPick, match, plan, experiment, run_scene, select_label


class PolicyTests(unittest.TestCase):
    def test_ambiguous(self):
        a=dict(rgb=[255,60,69],height=.06)
        self.assertIsNone(match([a,a],a))
        self.assertIsNone(match([dict(a,height=.1)],a))
        self.assertEqual(match([a],a),a)

    def test_label_requires_unique_pixel_support(self):
        rows=[dict(label="blue square",rgb=[71,137,239]),dict(label="blue square",rgb=[53,218,164])]
        self.assertEqual(select_label(rows,"blue square."),0)
        self.assertTrue(rows[1]["color_conflict"])
        self.assertIsNone(select_label(rows,"square."))
        self.assertIsNone(select_label([dict(rgb=[0,0,255])],"blue square."))

    def test_incomplete_frame_never_moves(self):
        step=Mock()
        job=VisualPick(Mock(),step,lambda:(np.zeros((40,40,3),np.uint8),
                       np.zeros((40,40)),np.eye(3)))
        self.assertEqual(job.run(0)["reason"],"missing_instance")
        step.assert_not_called()

    def test_bounds(self):
        robot=dict(ee_pos=[0.,0.,.20],ee_vel=[.3,0,0],held_object=False,gripper=1.)
        cmd,info=plan(robot,[.4,-.2,.1],0.,"jepa",np.full((9,3),200.))
        self.assertTrue(info["fallback"])
        self.assertLessEqual(np.linalg.norm([cmd.dx,cmd.dy,cmd.dz]),.017001)
        self.assertEqual(info["choice"],1)
        with self.assertRaises(ValueError):
            experiment(dict(action="run",selection=0,seed=8,mode="calibrated"),None)

    def test_incremental(self):
        rng=np.random.default_rng(2)
        samples=[dict(features=rng.normal(size=9)*.01,actual=np.zeros(3),raw=np.ones(3)*.001)
                 for _ in range(128)]
        bank=TransitionBank()
        for i in range(2):
            bank.add(i,statistics(samples))
        with self.assertRaises(ValueError):
            bank.add(1,statistics(samples))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"bank.json"
            bank.save(path)
            loaded=TransitionBank.load(path)
            np.testing.assert_array_equal(bank.weights(),loaded.weights())
            with self.assertRaises(ValueError):
                run(Path(d)/"overlap",1,base=path,start=1,count=2,size=2)
            with self.assertRaises(ValueError):
                run(Path(d)/"leak",1,start=30000,count=2,size=2)
            with self.assertRaises(FileExistsError):
                loaded.save(path)

    def test_gate(self):
        row=dict(seed=20,arm="frozen",success=True,settled=True,steps=200,
                 actual_mm=4.,raw_mm=4.,predicted_mm=4.,changed=1,compensated=2,fallback=0)
        candidate=dict(row,arm="calibrated",predicted_mm=1.)
        self.assertEqual(gate([row,candidate]),"candidate")
        self.assertEqual(gate([row,dict(candidate,settled=False)]),"reject")
        self.assertEqual(gate([row,dict(candidate,steps=220)]),"retain")
        with self.assertRaises(ValueError):
            gate([row,dict(candidate,seed=30)])


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"Optional physics")
class VisualIntegration(unittest.TestCase):
    def test_isolated_runtime_and_browser_roundtrip(self):
        result=experiment(dict(action="run",seed=876,selection=0,mode="jepa",fault="late_shift"),None)
        self.assertTrue(result["success"])
        self.assertTrue(result["settled"])
        self.assertEqual(result["relocks"],1)
        self.assertFalse(result["motion_authorized"])
        data=json.loads(json.dumps(result["episode"],allow_nan=False))
        self.assertEqual(data["physics_version"],4)
        self.assertEqual(replay(data)["visual"],dict(frames=9,verified=True,settled=True))
        data["events"][-1]["views"][-1]["objects"][0]["xy"][0] += .02
        with self.assertRaisesRegex(ValueError,"Visual divergence"):
            replay(data)

    def test_negative_controls(self):
        for fault,reason in [("hide","missing_instance"),("jump","moved_too_far"),
                             ("slip","lost_grip"),("blind_end","placement_unverified")]:
            with self.subTest(fault=fault):
                r,_=run_scene(0,fault=fault)
                self.assertEqual(r["reason"],reason)
                self.assertFalse(r["success"])
                if fault=="blind_end":
                    self.assertTrue(r["settled"])

    def test_right_target_and_calibration(self):
        path=Path(__file__).resolve().parents[1]/"benchmarks/results/phase8/bank.json"
        bank=TransitionBank.load(path)
        row,samples=run_scene(50001,selection=1,weights=bank.weights())
        self.assertTrue(row["success"] and row["settled"])
        self.assertLess(row["predicted_mm"],row["raw_mm"])
        self.assertEqual(len(samples),row["steps"])
        self.assertGreater(row["changed"],0)
