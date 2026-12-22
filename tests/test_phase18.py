"""Multi-task training, geometry, isolation and replay regression."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from benchmarks.dataset18 import shard, build
from benchmarks.train_phase18 import stream, fit, evaluate
from benchmarks.run_phase18 import grid, fresh, transfer
from rua.multitask_task import safe_window
from rua.multitask import DATA, TASKS, COLORS, STAGES, parse, prompt, decode, policy
from rua.shape_grasp import antipodal
from rua.visual_pick import Blocked, experiment
from rua.episode import replay


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.model = json.loads((DATA/"actor.json").read_text())

    def test_rebuild(self):
        root = DATA/"corpus"
        model = fit(root)
        for k in ("gain","match","language","goals","duration","grip"):
            np.testing.assert_allclose(model[k],self.model[k],atol=1e-7)
        for split in ("validation","test"):
            m = evaluate(root,model,split)
            self.assertEqual(m["episodes"],m["correct"])
            self.assertLess(m["rmse_mm"],.01)

    def test_disjoint(self):
        training = set()
        for split in ("train","validation","test"):
            for a in stream(DATA/"corpus",split):
                self.assertFalse(training.intersection(a["seed"]))
                training.update(a["seed"])
        self.assertEqual(len(training),9216)
        self.assertTrue(training.isdisjoint(s for s,*_ in [*grid(),*fresh(),*transfer()]))

    def test_bad_split(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"corpus"
            build(root,{"train":(0,8),"test":(6,3)})
            with self.assertRaisesRegex(ValueError,"leakage"):
                list(stream(root,"train"))

    def test_bad_command(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"corpus"
            build(root,{"train":(0,8)})
            a = shard(0,8)
            a["steps"][0,5] = 9999
            np.savez(root/"train-0.npz",**a)
            with self.assertRaisesRegex(ValueError,"invalid episodes"):
                list(stream(root,"train"))

    def test_return_window(self):
        def frames(t):
            return [dict(tick=k,obstacle=[.07*np.sin(k*.056),.05*np.cos(k*.044),.128])
                    for k in [t-4,t]]
        self.assertFalse(safe_window(frames(78),78,[.066,.19]))
        self.assertTrue(safe_window(frames(165),165,[.066,.19]))
        with self.assertRaises(Blocked):
            safe_window(frames(78),100,[.066,.19])

    def test_reproducibility(self):
        for k,v in shard(11,10).items():
            np.testing.assert_array_equal(v,shard(11,10)[k])

    def test_permutation(self):
        for name,c in enumerate(COLORS):
            for task in range(5):
                for en in (True,False):
                    rows = [dict(color=color,xy=[.1,.12]) for color in reversed(COLORS)]
                    result = decode(self.model,prompt(name,task,en),rows)
                    self.assertEqual(result["index"],3-name)
                    self.assertEqual(result["task"],TASKS[task])

    def test_conflicts(self):
        for t in ("不要检查红色","move red and blue to left","place yellow left or right",
                  "检查蓝色然后送去左边","inspect red near","红色","stop moving green"):
            with self.assertRaises(ValueError):
                parse(t)
        with self.assertRaises(ValueError):
            decode(self.model,"检查红色",[dict(color="red")]*2)
        with self.assertRaises(ValueError):
            experiment(dict(seed=10,multitask=1),None)

    def test_actions(self):
        for stage in STAGES:
            for task in TASKS:
                goal,cmd,g = policy(self.model,dict(task=task),dict(tcp=[-.18,.12,.093]),stage,True,np.zeros(3))
                self.assertLessEqual(np.linalg.norm(cmd),.0170001)
                self.assertGreater(goal@cmd,0)
                self.assertEqual(g,{"close":-1,"release":1}.get(stage,0))

    def test_grasp(self):
        for theta in (-.93,.22,.89):
            x,y = np.meshgrid(np.linspace(-.023,.023,21),np.linspace(-.043,.043,35))
            c,s = np.cos(theta),np.sin(theta)
            p = np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]@np.array([[c,s,0],[-s,c,0],[0,0,1]])
            pose = antipodal(p)
            self.assertAlmostEqual(np.linalg.det(pose["rotation"]),1.,places=6)
            self.assertLess(pose["aperture"],.05)
        with self.assertRaises(Blocked):
            antipodal(np.zeros((200,3)))


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("mujoco","scipy")),"requires simulation")
class SimulationTests(unittest.TestCase):
    def test_blind_and_replay(self):
        r = experiment(dict(seed=192000,multitask=True,prompt="把红色放到左区",action="run",fault="blind"),None)
        self.assertEqual((r["steps"],r["reason"]),(8,"vision_lost"))
        self.assertFalse(r["motion_authorized"])
        ep = json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertEqual(ep["physics_version"],13)
        self.assertFalse(replay(ep)["visual"]["verified"])
        ep["events"][0]["command"]["dx"] += .001
        with self.assertRaises(ValueError):
            replay(ep)
