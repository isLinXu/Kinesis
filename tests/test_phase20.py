import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from benchmarks.collect_phase20 import spec
from benchmarks.run_phase20 import CASES, CUSTOM, DEPENDENCY
from rua.goal_session import groups, order
from rua.interaction import camera
from rua.interaction_data import read
from rua.multitask import SITES
from rua.shape_world import ShapeWorld, decompose
from rua.visual_pick import Blocked, experiment

DATA = Path(__file__).resolve().parents[1]/"benchmarks/results/phase20"


class GeometryAndPlanning(unittest.TestCase):
    def test_mask_preserves_hole_and_mass(self):
        rows = ["11111","10001","10001","11111"]
        pieces = np.asarray(decompose(rows))
        area = pieces[:,2]*pieces[:,3]
        self.assertAlmostEqual(area.sum(), .0014)
        np.testing.assert_allclose(area @ pieces[:,:2], 0, atol=1e-9)
        self.assertFalse(np.any((np.abs(pieces[:,:2]) < pieces[:,2:]/2).all(1)))

    def test_reject_bad_mask(self):
        for mask in ([],["000"]*4,["110011"]*4,["101"]*11,["abc"]*5,["1111","111","1111"]):
            with self.assertRaises(ValueError):
                decompose(mask)

    def test_shape_split(self):
        for i in (0,8,9,8999,9000,9009,701999):
            seed,split,_,_ = spec(i)
            self.assertTrue(0<=seed<1000000)
            self.assertEqual(seed%10000>=9000,split=="test")

    def test_sparse_rays(self):
        env = ShapeWorld(730,CUSTOM)
        bgr,z,_ = env.rgbd()
        rgb,depth = camera(env)
        np.testing.assert_array_equal(rgb,bgr[::3,::4,::-1])
        np.testing.assert_array_equal(depth,np.clip(np.rint(z[::3,::4]*1000),0,2000))

    def test_order_changes_with_occupancy(self):
        pair = groups(DEPENDENCY)[1]
        xy = dict(red=SITES[0],green=[0,.18],blue=[.2,.12])
        self.assertEqual([j[1] for j in order(pair,xy,[0,0])[1]],["red","green"])
        xy["blue"] = SITES[1]
        self.assertFalse(order(pair,xy,[0,0])[1])

    def test_intent_guards(self):
        self.assertEqual(len(groups(";".join(["检查蓝色"]*12))),12)
        for text in ("检查红色+检查红色","红色放到左区+蓝色放到左近区","检查黄色",
                     "检查绿色+", "不要检查红色", ";".join(["检查蓝色"]*13)):
            with self.assertRaises(ValueError):
                groups(text)
        with self.assertRaises(ValueError):
            experiment(dict(seed=12,direct="true"),None)


class Corpus(unittest.TestCase):
    def test_provenance(self):
        raw = (DATA/"corpus/manifest.json").read_bytes()
        manifest = json.loads(raw)
        fit = json.loads((DATA/"fit.json").read_text())
        self.assertEqual(fit["corpus_sha256"],hashlib.sha256(raw).hexdigest())
        self.assertEqual(manifest["source"],"mujoco")
        audit = {row["seed"]:row for row in json.loads((DATA/"audit.json").read_text())}
        self.assertEqual(len(manifest["episodes"]),200)
        for i,row in enumerate(manifest["episodes"]):
            seed,split,prog,fault = spec(i)
            self.assertEqual((seed,split,prog,fault),(row["seed"],row["split"],row["program"],row["fault"]))
            if row["file"]:
                checked = audit.pop(seed)
                self.assertEqual((row["steps"],row["frames"]),(checked["steps"],checked["frames"]))
                self.assertEqual(hashlib.sha256((DATA/"corpus"/row["file"]).read_bytes()).hexdigest(),row["sha256"])
        self.assertFalse(audit)
        self.assertLess(fit["test"]["action_rmse_mm"],fit["wrong_color"]["action_rmse_mm"])
        self.assertLess(fit["test"]["action_rmse_mm"],fit["shuffled_view"]["action_rmse_mm"])

    def test_acceptance(self):
        rows = json.loads((DATA/"report.json").read_text())
        self.assertEqual(len(rows),len(CASES))
        for case,r in zip(CASES,rows):
            self.assertEqual(case,(r["seed"],r["program"],r["fault"],r["masks"],r["expected"]))
            self.assertTrue(r["passed"],r["seed"])
            self.assertEqual(r["network_calls"],r["steps"])
            self.assertEqual(r["review"]["completed"],r["completed"])
            self.assertEqual(r["reason"],case[-1])
            self.assertEqual(r["success"],case[-1]=="verified")
            self.assertEqual(r["completed"],sum(e["task"]=="checkpoint" for e in r["plan"]))


@unittest.skipUnless(importlib.util.find_spec("torch"),"requires CPU torch")
class Policy(unittest.TestCase):
    def test_action_independent_of_teacher_goal(self):
        from benchmarks.train_phase20 import segments
        a = read(DATA/"corpus/220000.npz")
        before = tuple(np.copy(x) for x in next(segments(a)))
        a["state"][:,11:] = 123.
        after = next(segments(a))
        for x,y in zip(before[:4],after[:4]):
            np.testing.assert_array_equal(x,y)
        self.assertEqual(before[2].shape[1],11)
        self.assertFalse(np.array_equal(before[4],after[4]))

    def test_training_rejects_damage(self):
        from benchmarks.train_phase20 import records
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            item = json.loads((DATA/"corpus/manifest.json").read_text())
            (root/"manifest.json").write_text(json.dumps(item))
            (root/"220000.npz").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError,"checksum"):
                next(records(root))
            item["episodes"][0]["split"] = "test"
            (root/"manifest.json").write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError,"invalid split"):
                next(records(root))

    def test_presence_independent_of_query_weights(self):
        from rua.direct_vla import DirectActor
        actor = DirectActor()
        actor.net.query.detach().fill_(2.)
        a = read(DATA/"corpus/220000.npz")
        frame = (0,a["rgb"][0],a["depth"][0])
        for color in ("red","blue","green"):
            actor.act(frame,"Inspect "+color,a["state"][0,:11],"approach",False,True)
        with self.assertRaisesRegex(Blocked,"target_unseen"):
            actor.act((0,np.zeros_like(frame[1]),frame[2]),"Inspect red",
                      a["state"][0,:11],"approach",False,True)

    def test_no_target(self):
        from rua.direct_vla import pixels
        with self.assertRaises(Blocked):
            pixels(np.zeros((64,76,3)),np.zeros((64,76)))

    def test_policy_replay_and_tamper(self):
        from rua.episode import replay
        r = experiment(dict(action="run",direct=True,prompt="检查绿色",seed=731,fault="blind"),None)
        self.assertFalse(r["motion_authorized"])
        self.assertEqual(r["steps"],8)
        self.assertFalse(replay(r["episode"])["visual"]["verified"])
        r["episode"]["events"][1]["state"]["grip"] = -1
        with self.assertRaisesRegex(ValueError,"divergence"):
            replay(r["episode"])
