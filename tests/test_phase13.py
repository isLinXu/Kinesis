"""Dependency closure, learned simulation programs, recovery, and replay."""
from copy import deepcopy
import importlib.util
import json
import unittest

from benchmarks.run_phase13 import trial
from rua.episode import replay
from rua.graph_task import choose_route, update, ROUTES
from rua.task_graph import LIBRARY, compose, decompose, discover, relations, schedule
from rua.visual_pick import Blocked


def tower(depth,x=0):
    return dict(xy=[x,.1],level=depth,rgb=[255,0,0])


class PlanningTests(unittest.TestCase):
    def test_deep_stack(self):
        for depth in (1,2,3,8,50,1500):
            graph = relations([tower(depth)])
            steps = decompose(graph,{"0/1":[0,0]},[(i+1,0) for i in range(depth-1)])
            self.assertEqual([k for k,_ in steps],[f"0/{i}" for i in range(depth,0,-1)])
            self.assertEqual(len({tuple(p) for k,p in steps}),depth)
            self.assertEqual(sum(n["rgb"] is not None for n in graph["nodes"].values()),1)

    def test_shared_prerequisite_and_checkpoint(self):
        graph = dict(blocked_by={"A":["top"],"B":["top"],"top":["lid"],"lid":[],"other":["other"]})
        moves = decompose(graph,{"A":[0,0],"B":[1,1]},[[2,2]],["lid"])
        self.assertEqual(moves[0],("top",[2,2]))
        self.assertCountEqual([k for k,_ in moves],["top","A","B"])

    def test_invalid_dag_and_reservations(self):
        for graph in ({"a":["b"]},{"a":["b"],"b":["a"]}):
            with self.assertRaises(ValueError):
                schedule(graph,["a"])
        with self.assertRaisesRegex(ValueError,"no_buffer"):
            decompose(relations([tower(3)]),{"0/1":[0,0]},[[1,1],[1,1],[0,0]])
        with self.assertRaisesRegex(ValueError,"conflicting"):
            decompose(relations([tower(2)]),{"0/1":[0,0],"0/2":[0,0]},[])

    def test_reject_moved_or_ambiguous(self):
        graph = relations([tower(1)])
        for rows in ([tower(1,.1)],[tower(1),tower(1,.1)]):
            with self.assertRaises(Blocked):
                update(graph,rows,0,[],[])

    def test_route_constraints(self):
        target = tower(1)
        self.assertIsNone(choose_route([target,dict(xy=ROUTES[0])],target,[]))
        with self.assertRaisesRegex(Blocked,"routes_exhausted"):
            choose_route([target],target,ROUTES)

    def test_search_alternate_decomposition(self):
        library = json.loads(LIBRARY.read_text())
        expected = compose(library)
        del library["macros"]["free-raised"]
        del library["macros"]["raised-free"]
        self.assertEqual(compose(library),expected)
        library["macros"]["free-aligned"]["actions"].reverse()
        with self.assertRaises(ValueError):
            compose(library)

    def test_skill_guard(self):
        for change in (dict(actions=["release"]),dict(actions=["external"]),dict(support=1)):
            library = json.loads(LIBRARY.read_text())
            library["macros"]["free-raised"].update(change)
            with self.assertRaises(ValueError):
                compose(library)

    def test_gate_rejects_overlap_and_false_success(self):
        from benchmarks.verify_phase13 import gate
        library = json.loads(LIBRARY.read_text())
        audit = json.loads((LIBRARY.parent/"audit.json").read_text())
        rows = json.loads((LIBRARY.parent/"paired.json").read_text())
        self.assertEqual(gate(library,[rows],audit)["verified"],24)
        with self.assertRaisesRegex(ValueError,"overlap"):
            gate(library,[rows,rows],audit)
        rows[0]["settled"] = False
        with self.assertRaisesRegex(ValueError,"unverified"):
            gate(library,[rows],audit)

    def test_paired_outcomes(self):
        rows = json.loads((LIBRARY.parent/"paired.json").read_text())
        self.assertEqual(len(rows),30)
        for row in rows:
            self.assertEqual(row["success"],row["settled"])
            self.assertEqual(row["reason"],"verified" if row["replans"]==2 else "retry_budget")
            if row["fault"]=="double_drop" and row["success"]:
                self.assertEqual(len(set(map(str,row["route"][-3:]))),3)


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("mujoco","scipy","cv2")),"Optional physics")
class GraphTests(unittest.TestCase):
    def test_mine_verified_source(self):
        source = json.loads((LIBRARY.parent.parent/"phase12/ui/visual.json").read_text())
        self.assertEqual(discover([source]),json.loads(LIBRARY.read_text()))
        source["events"][-1]["success"] = False
        with self.assertRaises(ValueError):
            discover([source])

    def test_recovery_and_tampering(self):
        r = trial((710000,0,"double_drop",2,True))
        self.assertTrue(r["success"] and r["settled"])
        self.assertFalse(r["motion_authorized"])
        self.assertEqual([p["task"] for p in r["plan"]],
                         ["uncover","uncover","retrieve","resume_retrieval","resume_retrieval","verified"])
        self.assertEqual(r["plan"][0]["graph"]["nodes"]["0/1"]["rgb"],None)
        self.assertIsNotNone(r["plan"][2]["graph"]["nodes"]["0/1"]["rgb"])
        ep = json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertTrue(replay(ep)["visual"]["verified"])
        bad = deepcopy(ep)
        bad["events"][-1]["plan"][1]["remaining"].clear()
        with self.assertRaisesRegex(ValueError,"graph divergence"):
            replay(bad)
        next(e for e in ep["events"] if e.get("phase")=="close")["phase"]="release"
        with self.assertRaisesRegex(ValueError,"primitive"):
            replay(ep)
