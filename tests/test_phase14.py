"""Offset support, rearrangement, replay and skill lifecycle regression."""
import importlib.util
import itertools
import json
import unittest

from rua.skill_history import HISTORY, choose, learn, summarize
from rua.spatial import KEYS, SITES, SPARE, assign, default_goals, holds, route, observe, overlap
from rua.visual_pick import Blocked, experiment


class SpatialTests(unittest.TestCase):
    def test_assignment(self):
        for side in (0,1):
            goals = default_goals(side)
            layout = assign(goals,{k:[0,0] for k in KEYS})
            self.assertEqual(sorted(layout.values()),list(range(4)))
            self.assertTrue(all(holds(SITES[layout[a]],rel,SITES[layout[b]]) for a,rel,b in goals))

    def test_invalid_constraints(self):
        for goals in ([],[["L1","left","L1"]],[["L0","under","R0"]],
                      [["L1","left","R0"],["R0","left","L1"]]):
            with self.assertRaises(ValueError):
                assign(goals,{k:[0,0] for k in KEYS})
        with self.assertRaises(ValueError):
            experiment(dict(spatial=True,seed=0,action="run"),None)

    def test_all_site_permutations(self):
        goal = dict(zip(KEYS,range(4)))
        for order in itertools.permutations(range(4)):
            state = dict(zip(KEYS,order))
            objects = {k:dict(xy=SITES[i]) for k,i in state.items()}
            for name,dest in route(objects,goal):
                self.assertNotIn(dest,state.values())
                state[name] = dest
            self.assertEqual(state,goal)

    def test_clear_spare_first(self):
        objects = {k:dict(xy=SITES[i]) for k,i in zip(KEYS,(1,0,2,3))}
        objects["R1"]["xy"] = [SPARE[0]+.04,SPARE[1]]
        moves = route(objects,dict(zip(KEYS,range(4))))
        self.assertEqual(moves[0],["R1",3])
        self.assertTrue(any(i==4 for _,i in moves))

    def test_offset_binding(self):
        top = dict(xy=[0,0],rgb=[0,255,0],level=2)
        parked = dict(top,xy=SITES[0],level=1)
        base = dict(xy=[.017,0],rgb=[255,0,0],level=1)
        self.assertEqual(overlap([0,0],[0,0]),1)
        self.assertEqual(overlap([0,0],[.1,0]),0)
        visible,edge = observe({"L1":top},[parked,base],"L1","overlap")
        self.assertEqual(visible["L0"],base)
        self.assertGreater(edge["overlap"],.5)
        for skill,row in (("aligned",base),("overlap",dict(base,xy=[.04,0])),
                          ("overlap",dict(base,rgb=top["rgb"]))):
            with self.assertRaises(Blocked):
                observe({"L1":top},[parked,row],"L1",skill)


class HistoryTests(unittest.TestCase):
    def test_incremental(self):
        rows = json.loads((HISTORY.parent/"train.json").read_text())
        partial = learn(summarize([]),rows[:4])
        with self.assertRaises(ValueError):
            choose(partial)
        final = learn(partial,rows[4:])
        self.assertEqual(final,json.loads(HISTORY.read_text()))
        self.assertEqual(choose(final),"overlap")
        self.assertEqual(final["states"]["aligned"]["state"],"retired")
        with self.assertRaises(ValueError):
            learn(final,rows[:1])
        final["states"]["aligned"]["state"] = "active"
        with self.assertRaises(ValueError):
            choose(final)

    def test_regression_and_requalification(self):
        samples = [["overlap",i,i%2,i<4 or i>=12] for i in range(20)]
        self.assertEqual(choose(summarize(samples[:4])),"overlap")
        self.assertEqual(summarize(samples[:12])["states"]["overlap"]["state"],"retired")
        with self.assertRaises(ValueError):
            choose(summarize(samples[:12]))
        self.assertEqual(choose(summarize(samples)),"overlap")

    def test_transfer_gate(self):
        from benchmarks.verify_phase14 import verify
        def load(name):
            return json.loads((HISTORY.parent/name).read_text())
        args = [load(name+".json") for name in ("train","history","skills","holdout")]
        self.assertEqual(verify(*args)["replanned"],4)
        args[-1][1]["replans"] = 0
        with self.assertRaises(ValueError):
            verify(*args)

    def test_false_success(self):
        rows = json.loads((HISTORY.parent/"train.json").read_text())
        rows[1]["audit"]["settled"] = False
        with self.assertRaises(ValueError):
            learn(summarize([]),rows)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("mujoco","scipy","cv2")),"Optional physics")
class SimulationTests(unittest.TestCase):
    def test_dynamic(self):
        from benchmarks.run_phase14 import trial
        from rua.episode import replay
        r = trial((840000,1,"shift",None,None))
        self.assertTrue(r["success"] and r["settled"])
        self.assertFalse(r["motion_authorized"])
        self.assertEqual((r["completed"],r["replans"]),(5,1))
        ep = json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertTrue(replay(ep)["visual"]["verified"])
        ep["events"][-1]["plan"][1]["changed"] = []
        with self.assertRaisesRegex(ValueError,"spatial divergence"):
            replay(ep)

    def test_baseline_stop(self):
        from benchmarks.run_phase14 import evaluate
        r = evaluate((840001,0,None,"aligned",None))
        self.assertEqual(r["reason"],"unsupported_offset")
        self.assertFalse(r["audit"]["verified"])
