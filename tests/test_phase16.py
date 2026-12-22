"""Visual-language actions, six-axis IK, failure repair and replay."""
import importlib.util
import json
import unittest
import numpy as np

from benchmarks.train_phase16 import fit
from rua.episode import replay
from rua.franka_kinematics import FrankaPandaKinematics
from rua.vla_policy import DATA, DEFAULT, choose
from rua.vla_geometry import grasp, reachable, clearance, cloud
from rua.vla_learning import selected, gate, BASE
from rua.visual_pick import Blocked


class PolicyTests(unittest.TestCase):
    def test_fit(self):
        self.assertEqual(fit(),json.loads((DATA/"weights.json").read_text()))

    def test_order_and_paraphrase(self):
        rows = [dict(color="blue"),dict(color="red")]
        for prompt in (DEFAULT,"帮我把红条摆在B区","Please bring the red piece to the right"):
            self.assertEqual(choose(prompt,rows)["index"],1)
            self.assertEqual(choose(prompt,rows[::-1])["index"],0)
            self.assertEqual(choose(prompt,rows)["site"],1)
        self.assertEqual(choose("把蓝的挪去左手边",rows)["site"],0)

    def test_visual_reference(self):
        rows = [dict(color="red",xy=[.15,0]),dict(color="green",xy=[-.2,0])]
        self.assertEqual(choose("把左边那根挪到右侧",rows)["color"],"green")
        self.assertEqual(choose("carry the rightmost bar to the left",rows)["index"],0)

    def test_abstain(self):
        rows = [dict(color="blue"),dict(color="red")]
        for p in ("不要移动红色到右边","把蓝色和红色放到右边","把红的放左边或右边","把绿色放到左边",
                  "move the red one","do not move blue to the left","the red block is on the left",None):
            with self.assertRaises(ValueError):
                choose(p,rows)
        with self.assertRaises(ValueError):
            choose(DEFAULT,rows[1:]*2)

    def test_repair_and_regression(self):
        d = json.loads((DATA/"skill.json").read_text())
        self.assertEqual(selected(d),dict(period=4,overpass=.38))
        d["pairs"][-1]["clearance"] = .01
        self.assertEqual(gate(d["failures"],d["pairs"]),BASE)
        with self.assertRaises(ValueError):
            selected(d)
        d["pairs"][0]["seed"] = d["failures"][0]["seed"]
        with self.assertRaises(ValueError):
            selected(d)


class GeometryTests(unittest.TestCase):
    def test_unproject(self):
        z = np.array([[.94,float("nan")],[.8,.9]])
        xyz = cloud(z,[[10,0,0],[0,10,0],[0,0,1]],np.ones((2,2),bool),.2)
        np.testing.assert_allclose(xyz,[[.2,0,.06],[.2,-.08,.2],[.29,-.09,.1]])

    def test_tilted_plane(self):
        x,y = np.meshgrid(np.linspace(-.025,.025,13),np.linspace(-.047,.047,25))
        normal = np.array([.13,-.18,1.])
        normal /= np.linalg.norm(normal)
        short = np.cross([.4,1.,0],normal)
        short /= np.linalg.norm(short)
        p = x.ravel()[:,None]*short+y.ravel()[:,None]*np.cross(normal,short)+[-.17,.1,.07]
        pose = grasp(p)
        self.assertEqual(pose["aperture"],.05)
        rot = np.array(pose["rotation"])
        np.testing.assert_allclose(rot[:,2],-normal,atol=1e-6)
        np.testing.assert_allclose(rot[:,1],short,atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(rot),1.)
        reachable(pose)
        with self.assertRaises(Blocked):
            reachable(dict(pose,tcp=[3,3,3]))

    def test_invalid_geometry(self):
        for p in (np.zeros((120,3)),np.zeros((100,2)),np.full((80,3),np.nan)):
            with self.assertRaises(Blocked):
                grasp(p)
        for rot in (-np.eye(3),np.ones((2,3)),np.eye(3)*2):
            with self.assertRaises(ValueError):
                FrankaPandaKinematics().solve_ik([0,0,.2],rotation=rot)

    def test_segment(self):
        self.assertEqual(clearance([-1,0,0],[1,0,0],[0,0,.1]),.1)
        self.assertEqual(clearance([0,0,0],[1,0,0],[-1,0,0]),1.)
        self.assertEqual(clearance([0,0,0],[0,0,0],[0,0,2]),2.)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("mujoco","scipy","cv2")),"Optional physics")
class SimulationTests(unittest.TestCase):
    def test_dynamic_replay(self):
        ep = json.loads((DATA/"ui/visual.json").read_text())
        self.assertTrue(replay(ep)["visual"]["verified"])
        step = next(e for e in ep["events"] if e["kind"]=="step")
        step["command"]["rotation"][0][0] = 12
        with self.assertRaises(ValueError):
            replay(ep)

    def test_camera_tamper(self):
        ep = json.loads((DATA/"ui/visual.json").read_text())
        ep["events"][-1]["views"][0]["objects"][0]["color"] = "green"
        with self.assertRaisesRegex(ValueError,"camera divergence"):
            replay(ep)

    def test_blind(self):
        from benchmarks.run_phase16 import trial
        r = trial(163000,"blind",None)
        self.assertFalse(r["success"] or r["motion_authorized"])
        self.assertEqual(r["reason"],"vision_lost")
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
