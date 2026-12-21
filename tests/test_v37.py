import unittest
from types import SimpleNamespace

import numpy as np
import torch
from benchmarks.summarize_v37 import compare, validate, metrics
from benchmarks.data_v37 import contacts
from jepa_lab.net_v37 import Dynamics
from jepa_lab.protocol_v37 import ARMS, BLIND, DEV, HOLDOUT, ROUNDS, SUITES, TASKS
from jepa_lab.regrasp_v37 import choose
from jepa_lab.v37 import filtered, can_repeat, reserve, DynamicServo


class DynamicTests(unittest.TestCase):
    def test_bounded_rigid_update(self):
        track = SimpleNamespace(pos=np.zeros(3),rot=np.eye(3))
        pos,rot = filtered(track,np.array([50.,-50.,0.,2.,-3.,1.]))
        self.assertLessEqual(np.max(abs(pos)),.079)
        np.testing.assert_allclose(rot.T@rot,np.eye(3),atol=1.e-8)
        self.assertAlmostEqual(np.linalg.det(rot),1.)
        np.testing.assert_allclose(track.pos,np.zeros(3))
        self.assertGreater(np.linalg.norm(rot-track.rot),.1)

    def test_contact_and_support_labels(self):
        def contact(a,b,z):
            return SimpleNamespace(geom1=a,geom2=b,frame=[0.,0.,z])
        data = SimpleNamespace(ncon=3,contact=[contact(0,1,.1),contact(2,0,1.),contact(1,3,1.)])
        env = SimpleNamespace(sim=SimpleNamespace(data=data))
        bodies = ["cup_1_main","gripper0_left","table","book"]
        self.assertEqual(contacts(env,"cup_1",bodies),(1,1))
        self.assertEqual(contacts(env,"book",bodies),(1,0))
        self.assertEqual(contacts(env,"plate",bodies),(0,0))

    def test_physics_participates_in_release(self):
        net = Dynamics(12)
        x = torch.ones(3,12)
        pose,physical,y,offset = net(x)
        self.assertEqual(pose.shape,(3,6))
        self.assertEqual(physical.shape,(3,4))
        self.assertLessEqual(offset.abs().max().item(),1.)
        y.sum().backward()
        self.assertGreater(net.physical.weight.grad.abs().sum().item(),0.)

    def test_remaining_budget(self):
        self.assertEqual(reserve(["turnon","on","close"]),267)
        self.assertFalse(can_repeat(201,["in"]))
        self.assertTrue(can_repeat(202,["in"]))
        ctrl = DynamicServo.__new__(DynamicServo)
        ctrl.arm,ctrl.ops,ctrl.slot,ctrl.budget,ctrl.step = "full",["on","in"],0,450,310
        ctrl.counts = {"blocked":0}
        self.assertFalse(ctrl.retry())
        self.assertEqual(ctrl.counts["blocked"],1)

    def test_pickup_rejects_other_and_goal(self):
        obj = np.array([0.,0.,.9])
        dst = obj+[.12,0.,0.]
        other = obj+[0.,.07,0.]
        self.assertIsNone(choose([(1.,dst),(.8,other),(.2,obj)],obj,dst,[other]))
        np.testing.assert_allclose(choose([(.7,obj)],obj,dst,[other]),obj)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.s = SUITES[0]
        self.rows = [dict(task=f"{self.s}:{t}",init=i,arm=a,state=str(i),settled=str(i),rgb=str(i),
                          seed=37000+i,known=t not in HOLDOUT[self.s],instruction=str(t),steps=220,
                          post=[],success=False,stable=False,probes=[],forced=0,trigger=None,events=[],
                          raw=None,error=None,counts=dict(pose_updates=0,support_wait=0,replan=0,
                          blocked=0,fast=0,subgoal_checks=0,active=0,corrected=0,pickup_search=0))
                     for t in range(10) for i in BLIND for a in (ARMS if i==BLIND[0] else ("full",))]

    def test_split(self):
        self.assertFalse(set(BLIND)&{*range(40),41,42,43,44,46,47,48,49,DEV})
        self.assertFalse(set(ROUNDS[0])&set(ROUNDS[1]))
        for suite,ids in TASKS.items():
            self.assertFalse(set(ids)&set(HOLDOUT[suite]))
        self.assertEqual(len(validate(self.s,self.rows)),100)

    def test_unsealed_behavior_rejected(self):
        for patch in [dict(events=[[50,0,"check",170,.6]]),dict(rgb="wrong"),dict(steps=300),
                      dict(trigger=60,forced=8),dict(success=True),dict(arm="v36")]:
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                validate(self.s,[dict(self.rows[0],**patch),*self.rows[1:]])
        with self.assertRaises(ValueError):
            validate(self.s,self.rows[:-1])

    def test_search_only_allows_translation(self):
        row = next(r for r in self.rows if r["arm"]=="no_pose")
        row.update(raw=[40.,5.],error=[25.,5.])
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)
        row["counts"]["pickup_match"] = 1
        validate(self.s,self.rows)
        row["error"][1] = 8.
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)
        row["error"][1] = 5.
        row["counts"]["pose_updates"] = 1
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)

    def test_disturbance_duration(self):
        row = next(r for r in self.rows if r["arm"]=="slip")
        row.update(trigger=215,forced=5)
        validate(self.s,self.rows)
        row["forced"] = 8
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)

    def test_metrics(self):
        row = dict(self.rows[0],checks=[[0,True,.7],[1,False,.65]],retries=0,
                   final=[True,False],physical=0,moving=0,probes=[[.75,True]])
        result = metrics([row])
        self.assertEqual(result["confusion"],[[0,1],[0,1]])
        self.assertAlmostEqual(result["release"]["brier"],.0625)
        self.assertEqual(compare([row],{row["task"]:dict(row,success=True)},"success")["lost"],1)
