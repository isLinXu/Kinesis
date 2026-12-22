"""Offline regression without local transformer weights or device connections."""
import importlib.util
import json
import unittest

import numpy as np

from rua.episode import replay
from rua.foundation_task import decide, optimize, run
from rua.offline_policy import DATA, act, fit
from rua.pixel_actor import features, predict
from rua.reconstruction import plane, reconstruct, scan
from rua.visual_pick import Blocked


def read(name):
    return json.loads((DATA/(name+".json")).read_text())


class PolicyTests(unittest.TestCase):
    def test_fit_and_failure_credit(self):
        demos = read("demos")
        policy = fit(demos)
        self.assertEqual(policy["samples"],1074)
        self.assertEqual(policy["skill"],{"period":4,"overpass":.38})
        self.assertLess(policy["values"]["blocked/0.0"],0)
        self.assertGreater(policy["values"]["blocked/0.38"],0)
        np.testing.assert_allclose(policy["speed"],read("policy")["speed"])
        self.assertFalse(set(policy["seeds"])&{d["seed"] for d in read("ground")})
        for d in demos:
            if not d["success"]:
                d["steps"][0][-1][0] = 999
        self.assertEqual(fit(demos)["speed"],policy["speed"])

    def test_action_envelope(self):
        policy = read("policy")
        for stage,limit,grip in [("lift",.014,0),("release",.017,1),("close",.017,-1)]:
            for d in [0,1e-6,.01,.05,.5]:
                cmd,g = act(policy,stage,[0,d,0],[0,0,0])
                self.assertEqual(g,grip)
                self.assertLessEqual(np.linalg.norm(cmd),limit+1e-9)
                self.assertEqual(cmd[0],0)
                self.assertGreaterEqual(cmd[1],0)

    def test_evidence(self):
        for e,idx in zip(read("ground"),[1,2,1,2]):
            rows = [dict(color=c) for c in e["colors"]]
            action = decide(e["prompt"],rows,e["scores"])
            self.assertEqual(2*action["index"]+action["site"],idx)
            for p in ([0,0,0,0,1],[.2]*5,[float("nan")]*5,[1,0,0,0,0]):
                with self.assertRaises(ValueError):
                    decide(e["prompt"],rows,p)
            with self.assertRaises(ValueError):
                decide("不要"+e["prompt"],rows,e["scores"])

    def test_transfer_and_guard(self):
        for e,idx in zip(read("transfer"),[3,0,3,0]):
            rows = [dict(color=c) for c in e["colors"]]
            action = decide(e["prompt"],rows,e["scores"])
            self.assertEqual(2*action["index"]+action["site"],idx)
            with self.assertRaises(ValueError):
                decide(e["prompt"],rows,[str(v) for v in e["scores"]])
        with self.assertRaises(ValueError):
            replay(dict(schema=1,physics_version=12,simulation=True,events=[],ticks=0,count=0,dropped=0))

    def test_geometry_gates(self):
        with self.assertRaises(Blocked):
            reconstruct([(0,None),(0,None)])
        with self.assertRaises(Blocked):
            plane(np.zeros((150,3)))
        with self.assertRaises(Blocked):
            optimize([0,0,.2],[.25,0,.3],[0,0,.2],[0,0,0])
        a,gap = optimize([-.2,.1,.245],[.26,-.14,.38],[0,0,.128],[.002,.001,0])
        self.assertGreaterEqual(gap,.18)
        self.assertGreater(a[2],.245)

    def test_attention_changes_with_language(self):
        image = np.array([[[85,69,228],[239,137,71]]],dtype=np.uint8)
        f = features((image,np.ones((1,2)),[[2,0,.5],[0,2,0],[0,0,1]]))
        for prompt,direction in [("红色",-1),("blue",1)]:
            cmd = predict(read("pixel"),f,prompt,np.array([0.,0.,.24]))
            self.assertGreater(direction*cmd[0],.015)


@unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("mujoco","scipy")),"requires Panda")
class PhysicsTests(unittest.TestCase):
    def test_reconstruction(self):
        from rua.visual_scene import FoundationPanda
        env = FoundationPanda(170000)
        for i,row in enumerate(scan(env)):
            obj = env.objects[f"body_{i}"]
            pose = row["pose"]
            rot = np.asarray(pose["rotation"])
            axis = env.data.body(obj.obj_id).xmat.reshape(3,3)[:,2]
            self.assertGreater(-rot[:,2]@axis,.999)
            self.assertLess(np.linalg.norm(np.array(pose["tcp"])-obj.pos-.019*axis),.004)
            self.assertGreaterEqual(row["views"],2)
            self.assertAlmostEqual(np.linalg.det(rot),1.,places=6)

    def test_interruption_and_tampering(self):
        e = read("ground")[0]
        r = run(e["seed"],e["prompt"],"blind",e)
        self.assertEqual((r["reason"],r["steps"]),("vision_lost",8))
        trace = json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertEqual(trace["events"][0]["command"]["source"],"visual_attention")
        self.assertFalse(replay(trace)["visual"]["verified"])
        trace["events"][0]["command"]["dx"] += .001
        with self.assertRaises(ValueError):
            replay(trace)
