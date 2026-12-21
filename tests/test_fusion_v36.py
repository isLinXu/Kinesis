import unittest
import numpy as np

from jepa_lab.fusion_v36 import pick_peak, spread
from benchmarks.summarize_paired_v36 import ARMS, STARTS, contrast, validate


class FusionTests(unittest.TestCase):
    def test_separation_only_when_sharing_support(self):
        a = np.zeros(3)
        b = np.array([0.,.2,0.])
        self.assertAlmostEqual(-.032+spread(0,[a,b],0),0.)
        self.assertAlmostEqual(.032+spread(1,[a,b],1),0.)
        # An initial non-grasp subgoal must not consume the first position.
        self.assertAlmostEqual(.032+spread(0,[a,a],1),-.032)
        self.assertAlmostEqual(.032+spread(1,[a,a],2),.032)

    def test_verified_reacquisition(self):
        origin = np.zeros(3)
        goal = np.array([.25,0.,0.])
        point = np.array([.13,0.,0.])
        self.assertIsNone(pick_peak([(.38,origin)],origin,goal,[]))
        self.assertIsNone(pick_peak([(1.,goal)],origin,goal,[],goal))
        self.assertIsNone(pick_peak([(1.,point)],origin,goal,[]))
        self.assertIsNone(pick_peak([(1.,point)],origin,goal,[point],point))
        self.assertIs(pick_peak([(1.,point)],origin,goal,[],point),point)

    def test_task_clustered_contrast(self):
        pairs = {(str(t),i):{"fusion":{"stable":True},"open":{"stable":False}}
                 for t in range(2) for i in STARTS}
        result = contrast(pairs,"open","stable")
        self.assertEqual(result["gain"],4)
        self.assertEqual(result["task_flip_p"],.5)

    def test_complete_matched_starts(self):
        plan = dict(arms=ARMS,starts=STARTS,budgets={"suite":220},holdout={"suite":[]},seed=36000)
        records = [dict(task=f"suite:{t}",init=i,seed=36000+i,arm=a,lock="v",
                        candidate="f" if a=="fusion" else None,known=True,instruction=str(t),
                        state=i,settled=i,rgb=i,device="cpu",mujoco="3",steps=60,
                        success=True,stable=False,post=[False]+[True]*9)
                   for t in range(10) for i in STARTS for a in ARMS]
        def check(rows):
            return validate(plan,"v","f",rows)
        self.assertEqual(len(check(records)),20)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            check(records[:-1])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            check(records+records[:1])
        for k,v in (("post",[True]*10),("settled",0),("rgb",0),("candidate","changed"),
                    ("instruction","wrong"),("seed",2),("steps",221)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                check(records[:-1]+[dict(records[-1],**{k:v})])


class InterventionTests(unittest.TestCase):
    def test_only_first_pick_is_blocked(self):
        from benchmarks.recovery_v36 import inject
        from types import SimpleNamespace
        ctrl = SimpleNamespace(slot=0,step=0,control=lambda *_: np.ones(7))
        events = {}
        inject(ctrl,events)
        for attempt in range(2):
            for phase,length in (("close",11),("lift",12)):
                ctrl.phase = phase
                for age in range(length):
                    ctrl.age = age
                    action = ctrl.control(None,None,None)
                    blocked = attempt==0 and (phase=="close" or age<5)
                    self.assertEqual(action[6],-1. if blocked else 1.)
                    np.testing.assert_array_equal(action[:6],np.ones(6))
                    ctrl.step += 1
        self.assertEqual(events,dict(forced=16,lift=11,finished=True))
