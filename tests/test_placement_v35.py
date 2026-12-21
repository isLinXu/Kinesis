import unittest
from unittest.mock import patch
import numpy as np

from benchmarks.summarize_paired_v35 import validate, stats
from jepa_lab.placement_v35 import PlacementServo, Reference, shared_scene, identity_shift


class PlacementTests(unittest.TestCase):
    def test_occlusion_and_ambiguous_identity(self):
        origin = np.array([0.,0.,.8])
        anchor = origin + [.02,0.,0.]
        self.assertIsNone(identity_shift(anchor,.81,origin,[]))
        self.assertIsNone(identity_shift(anchor,.95,origin,[anchor+[.005,0.,0.]]))
        self.assertIsNone(identity_shift(anchor+[0.,0.,.04],.95,origin,[]))
        np.testing.assert_allclose(identity_shift(anchor,.95,origin,[]),[.02,0.,0.])

    def test_native_bank_is_not_refitted(self):
        scene = dict(slots=[{}])
        result,kind = shared_scene({"pick":scene}, {}, "pick")
        self.assertIs(result,scene)
        self.assertEqual(kind,"native")

    def test_shared_expansion(self):
        slot = dict(noun="bowl",static={"a":1})
        result,kind = shared_scene({},{"pick":dict(slots=[[slot]],cameras=[1])},"pick")
        self.assertEqual(kind,"extended")
        self.assertIs(result["slots"][0]["dynamic"],slot["static"])
        self.assertNotIn("dynamic",slot)

    def servo(self):
        ctrl = PlacementServo({"bowl":dict(slots=[{},{}])},"bowl","full")
        ctrl.initial = [dict(center=np.array([x,0.,.8]),grasp=np.array([x,0.,.83]),
                             dest=np.array([0.,.1,.8]),drawer=False) for x in (.1,.2)]
        ctrl.pose = ctrl.initial[0].copy()
        return ctrl

    def test_slow_descent_and_restore_destination(self):
        ctrl = self.servo()
        ctrl.phase = "place"
        target = ctrl.pose["dest"]
        def act(obj,*args):
            self.assertAlmostEqual(obj.pose["dest"][2],.786)
            return np.array([0.,0.,-.7,0.,0.,0.,1.])
        with patch.object(Reference,"act",act):
            result = ctrl.act(np.zeros(9))
        self.assertAlmostEqual(result[2],-.22)
        self.assertIs(ctrl.pose["dest"],target)
        self.assertEqual(ctrl.brakes,1)

    def test_bounded_revisit(self):
        ctrl = self.servo()
        def finish(obj,*args):
            obj.enter("done")
            return np.zeros(7)
        with patch.object(Reference,"act",finish),patch.object(ctrl,"locate",return_value=np.zeros(3)):
            for expected in ("approach","done"):
                ctrl.phase,ctrl.age,ctrl.slot = "retract",6,1
                ctrl.act(np.zeros(9),np.zeros(1))
                self.assertEqual(ctrl.phase,expected)
        self.assertEqual(ctrl.returns,1)

    def test_reject_unmatched_or_unstable_pair(self):
        plan = dict(budgets={"x":220},starts={"standard":[38]},probes=[],post=10)
        r = dict(init=38,seed=35038,state="s",settled="p",rgb="first",steps=45,
                 success=True,stable=True,post=[True]*10)
        doc = dict(task="x:0",condition="standard",lock="a",device="cpu",mujoco="3",
                   results={"v34":r,"v35":dict(r,rgb="other")})
        with self.assertRaisesRegex(ValueError,"Mismatched"):
            validate(plan,"a",[doc])
        doc["results"]["v35"] = dict(r,post=[False]+[True]*9)
        with self.assertRaisesRegex(ValueError,"Invalid outcomes"):
            validate(plan,"a",[doc])

class RecoveryTests(unittest.TestCase):
    def test_five_step_disturbance(self):
        from benchmarks.regrasp_v35 import disturbance
        class Stub:
            phase,slot,age,step = "lift",1,0,100

            def act(self,*args):
                self.step+=1
                self.age+=1
                return np.ones(7)
        events={}
        controller=disturbance(Stub,events)()
        self.assertEqual([controller.act(None)[6] for _ in range(10)],
                         [1]*3+[-1]*5+[1]*2)
        self.assertEqual(events["forced"],5)

    def test_unexpected_finger_opening(self):
        from jepa_lab.regrasp_v35 import RegraspServo
        ctrl = RegraspServo({"a":dict(slots=[{},{}])},"a","full")
        ctrl.initial = [{},{}]
        ctrl.phase = "lift"
        with patch.object(PlacementServo,"act",return_value=None):
            for age,width in enumerate([.035,.036,.04,.053]):
                ctrl.age=age
                ctrl.act(np.r_[np.zeros(7),width,0.])
        self.assertEqual((ctrl.retries,ctrl.phase,ctrl.opening_events),(1,"retry",1))

    def test_validate_all_conditions(self):
        plan=dict(budgets={"bench":220}, starts={"standard":[38,47],"yaw":[38],"view":[38]},
                  probes=[("bench",0)],post=10)
        docs=[]
        for condition in ("standard","view","yaw"):
            for start in plan["starts"][condition]:
                for tid in (range(10) if condition=="standard" else [0]):
                    result=dict(init=start,seed=35000+start,state=str(start),
                                settled="changed" if condition=="yaw" else "base",rgb=condition,
                                steps=55,success=True,post=[True]*10,stable=True)
                    docs.append(dict(task=f"bench:{tid}",condition=condition,lock="k",device="cpu",
                                     mujoco="3",bank="native",instruction="pick",
                                     results=dict(v34=result,v35=result.copy())))
        self.assertEqual(len(validate(plan,"k",docs)),22)
        with self.assertRaisesRegex(ValueError,"Incomplete coverage"):
            validate(plan,"k",docs[:-1])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            validate(plan,"k",docs+[docs[-1]])

    def test_carry_guard_discards_stale_gate_on_retry(self):
        from jepa_lab.carry_v35 import CarryServo
        ctrl = object.__new__(CarryServo)
        ctrl.initial = [{}, {}]
        ctrl.phase, ctrl.age = "carry", 0
        ctrl.offset = np.zeros(3)
        ctrl.attempts = ctrl.retries = 0
        ctrl.arm = "full"
        p = np.zeros(9)
        p[7] = .02
        with patch.object(PlacementServo, "act") as act:
            ctrl.act(p, None, "gate")
            ctrl.age = 1
            p[7] = .03
            ctrl.act(p, None, "gate")
            self.assertEqual(ctrl.phase, "carry")
            self.assertEqual(act.call_args.args[-1], "gate")
            ctrl.age = 2
            ctrl.act(p, None, "gate")
            self.assertEqual(ctrl.phase, "retry")
            self.assertEqual(ctrl.loss_events, 1)
            self.assertIsNone(act.call_args.args[-1])
