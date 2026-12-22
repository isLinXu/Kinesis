import importlib.util
import json
import unittest
import numpy as np
from benchmarks.import_phase19 import align,ingest
from pathlib import Path
from tempfile import TemporaryDirectory
from rua.interaction import program
from rua.interaction_data import DATA,read,validate
from rua.visual_pick import Blocked,experiment
from rua.concave import contacts
from rua.episode import replay


class RecordingTests(unittest.TestCase):
    def test_manifest(self):
        manifest = json.loads((DATA/"corpus/manifest.json").read_text())
        seen = set()
        for row in manifest["episodes"]:
            self.assertNotIn(row["seed"],seen)
            seen.add(row["seed"])
            a = read(DATA/"corpus"/row["file"])
            self.assertEqual(len(a["time"]),row["steps"])
            self.assertEqual(len(a["rgb"]),row["frames"])
            self.assertEqual(row["success"],bool(a["success"]))
            self.assertTrue(np.allclose(a["after"][:-1],a["state"][1:,:3],atol=1e-6))
            self.assertEqual(row["fault"]=="jam",not row["success"])
        self.assertEqual(len(seen),24)

    def test_closed_loop_report(self):
        rows = json.loads((DATA/"report.json").read_text())
        self.assertEqual(len(rows),10)
        seeds = {r["seed"] for r in json.loads((DATA/"corpus/manifest.json").read_text())["episodes"]}
        self.assertTrue(seeds.isdisjoint(r["seed"] for r in rows))
        self.assertEqual(len({r["seed"] for r in rows}),10)
        for row in rows:
            self.assertTrue(row["passed"])
            self.assertEqual(row["steps"],row["network_calls"])
            self.assertEqual(row["success"],row["review"]["verified"])
            self.assertEqual(row["completed"],sum(e["task"]=="checkpoint" for e in row["plan"]))
            if row["fault"] in ("miss","slip"):
                self.assertEqual(row["review"]["retries"],1)
                self.assertTrue(any(e["task"]=="rescan" for e in row["plan"]))
                if row["fault"]=="slip":
                    self.assertTrue(any(e["task"]=="slip" for e in row["plan"]))

    def test_bad_record(self):
        for name in ["rotation","action","time","frame","depth","held"]:
            a = read(DATA/"corpus/211000.npz")
            a[name][:] = 0 if name!="action" else 1.
            with self.assertRaises(ValueError):
                validate(a,"mujoco")

    def test_external_alignment_with_synthetic_fixture(self):
        a = read(DATA/"corpus/211000.npz")
        with self.assertRaises(ValueError):
            align(a)
        a.update(source=np.array("physical_declared"),camera_id=np.array("fixture"),
                 robot_id=np.array("fixture"),calibration_id=np.array("fixture"))
        with self.assertRaisesRegex(ValueError,"recent"):
            align(a)
        for k in ("rgb","depth"):
            a[k] = a[k][a["frame"]]
        a["frame_time"] = a["time"]-.002
        np.testing.assert_array_equal(align(a)["frame"],np.arange(len(a["time"])))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez_compressed(root/"fixture.npz",**a)
            spec = root/"spec.json"
            row = dict(file="fixture.npz",split="train")
            spec.write_text(json.dumps([row]))
            ingest(spec,root/"external")
            imported = root/"external/record-0.npz"
            self.assertTrue(read(imported,"physical_declared")["success"])
            with self.assertRaises(ValueError):
                read(imported)
            spec.write_text(json.dumps([row,dict(row,split="test")]))
            with self.assertRaisesRegex(ValueError,"duplicate"):
                ingest(spec,root/"bad")
            self.assertFalse((root/"bad").exists())
        a["frame_time"] += .005
        with self.assertRaises(ValueError):
            align(a)

    def test_program(self):
        self.assertEqual(len(program("检查红色；Move blue to the right bin; 检查绿色")),3)
        for text in ["inspect yellow","不要检查蓝色","检查红色；","检查红色；"*6+"检查蓝色"]:
            with self.assertRaises(ValueError):
                program(text)
        with self.assertRaises(ValueError):
            experiment(dict(seed=42,sequence=1),None)

    def test_reject_gap(self):
        x,y = np.meshgrid(np.r_[np.linspace(-.024,-.018,6),np.linspace(.018,.024,6)],np.linspace(-.045,.045,46))
        p = np.c_[x.ravel(),y.ravel(),np.full(x.size,.06)]
        with self.assertRaises(Blocked):
            contacts(p)

    def test_antipodal(self):
        x,y = np.meshgrid(np.linspace(-.04,.04,41),np.linspace(-.048,.048,49))
        keep = (abs(x)<.021)|(y>.024)
        pose = contacts(np.c_[x[keep],y[keep],np.full(keep.sum(),.06)])
        self.assertLess(pose["tcp"][1],.012)
        self.assertAlmostEqual(np.linalg.det(pose["rotation"]),1.,places=6)


@unittest.skipUnless(importlib.util.find_spec("torch"),"requires torch")
class NeuralTests(unittest.TestCase):
    def test_route(self):
        from rua.interaction_policy import Actor
        from rua.multitask import COLORS,prompt
        actor = Actor()
        for i in range(3):
            for k in range(5):
                rows = {c:dict(color=c,xy=[-j,0]) for j,c in enumerate(COLORS[:3])}
                self.assertEqual(actor.select(prompt(i,k,True),rows),(COLORS[i],k))

    @unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"requires Panda")
    def test_replay(self):
        r = experiment(dict(seed=212004,sequence=True,action="run",prompt="检查绿色",fault="blind"),None)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual((r["reason"],r["steps"]),("vision_lost",8))
        ep = json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertFalse(replay(ep)["visual"]["verified"])
        ep["events"][0]["pads"][0][0] += .1
        with self.assertRaises(ValueError):
            replay(ep)
