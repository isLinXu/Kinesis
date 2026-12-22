"""Multi-step rollout, conservative association, retention, and physical playback."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

from benchmarks.run_phase9 import curriculum, decision, run
from rua.episode import replay
from rua.horizon import shoot, rollout_errors
from rua.table_tracks import TableTracks
from rua.transition_bank import TransitionBank
from rua.visual_pick import experiment, predictor, run_scene


ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT/"benchmarks/results/phase8/bank.json"


class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.w = TransitionBank.load(BANK).weights()
        self.robot = dict(ee_pos=[0.,0.,.082],ee_vel=[.25,0.,0.],gripper=.2,held_object=True)

    def test_closed_loop_rollout(self):
        cmd,s = shoot(predictor(),self.robot,[.2,.15,.1],0.,self.w)
        self.assertEqual(len(s["costs"]),7)
        self.assertEqual(len(s["path"]),5)
        np.testing.assert_allclose(s["before"]+s["predicted"],s["path"][0],atol=1e-7)
        self.assertLessEqual(np.linalg.norm([cmd.dx,cmd.dy,cmd.dz]),.014001)
        self.assertGreater(np.linalg.norm(np.subtract(s["path"][4],s["path"][0])),.02)
        with self.assertRaises(ValueError):
            shoot(predictor(),self.robot,[0,0,0],0.,self.w,horizon=1)

    def test_future_collision_and_invalid_model_stop(self):
        # Initially clear. Obstacle enters payload envelope later in rollout.
        obstacle = dict(xy=[.103,0.],height=.08,width=.05)
        self.assertIsNone(shoot(predictor(),self.robot,[.2,0,.082],0.,self.w,[obstacle]))
        self.assertIsNone(shoot(predictor(),self.robot,[.2,0,.082],0.,self.w*1000))
        with self.assertRaises(ValueError):
            experiment(dict(action="run",seed=5,selection=0,mode="mpc"),None)

    def test_tracking_occlusion_duplicate_and_recovery(self):
        obj = dict(xy=[-.2,.1],height=.07,width=.052,bbox=[1,1,16,16],support=220,rgb=[55,120,240])
        other = dict(obj,xy=[.2,.1])
        tracks = TableTracks([obj,other],0)
        tracks.update(8,[other,dict(obj,support=130)])
        self.assertEqual(tracks.visible,{1})
        tracks.update(16,[other,obj,obj])
        self.assertEqual(tracks.visible,{1})
        tracks.explore(16,[0.,0.,.24])
        self.assertEqual(len(tracks.explorations[0]["utilities"]),3)
        snapshot = tracks.update(24,[other,obj])
        self.assertEqual(tracks.recovered,1)
        self.assertEqual(snapshot[0]["xy"],obj["xy"])
        self.assertEqual(snapshot[0]["age"],0)

    def test_long_term_gate(self):
        row = dict(seed=88,selection=0,fault=None,steps=200,success=True,settled=True,
                   actual_mm=2.,forecast=dict(rmse_mm=[.5,1.,1.5,2.,2.5]))
        self.assertEqual(decision([row],[row]),"eligible")
        self.assertEqual(decision([row],[dict(row,settled=False)]),"reject")
        self.assertEqual(decision([row],[dict(row,steps=230)]),"retain")
        with self.assertRaises(ValueError):
            decision([row],[dict(row,selection=1)])
        self.assertNotEqual(curriculum([row],90)[1:],(0,None))
        with self.assertRaisesRegex(ValueError,"Reused"):
            run(Path("unused"),0,2,2,1)

    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            experiment(dict(action="preview",seed=876,clutter="true"),None)


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"Optional physics")
class ClosedLoopTests(unittest.TestCase):
    def test_mpc_clutter(self):
        w = TransitionBank.load(BANK).weights()
        r,samples = run_scene(876,0,weights=w,clutter=True,mode="mpc",runtime=True,fault="late_shift")
        self.assertTrue(r["success"] and r["settled"])
        self.assertGreater(r["recovered"],0)
        self.assertEqual(len(r["explorations"]),1)
        self.assertEqual(len(samples),r["steps"])
        self.assertLess(rollout_errors(predictor(),samples,w)["rmse_mm"][-1],6.)
        ep = json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertEqual(ep["physics_version"],5)
        self.assertTrue(replay(ep)["visual"]["verified"])
        ep["events"][-1]["views"][1]["tracks"][0]["age"] += 2
        with self.assertRaisesRegex(ValueError,"track divergence"):
            replay(ep)

    def test_neighbor_disturbance(self):
        r,_ = run_scene(0,0,clutter=True,mode="mpc",weights=TransitionBank.load(BANK).weights(),fault="neighbor")
        self.assertEqual(r["reason"],"neighbor_changed")
        self.assertLess(r["steps"],10)
        self.assertFalse(r["success"])
