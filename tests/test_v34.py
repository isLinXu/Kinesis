import unittest
import numpy as np

from benchmarks.summarize_v34 import validate
from jepa_lab.protocol_v34 import TRAIN, DEV, BLIND
from jepa_lab.spatial_v34 import (project, unproject, frame, keypoints, errors, register,
                                  fit_anchor)
from jepa_lab.v34 import Servo
import torch


class PoseTests(unittest.TestCase):
    def test_projection_and_metric_landmarks(self):
        cam = dict(origin=np.array([0.,0.,1.]),rot=np.diag([1.,-1.,-1.]),f=200.)
        center = np.array([.04,.12,.2])
        np.testing.assert_allclose(unproject(project(center,cam),center[2],cam),center)
        pts = keypoints(center,np.eye(3))
        np.testing.assert_allclose(np.linalg.norm(pts-center,axis=1),.035)

    def test_registration_recovers_shift(self):
        cam = dict(origin=np.zeros(3),rot=np.eye(3),f=200.)
        xyz = np.array([.0025,.0025,1.])
        image = np.random.default_rng(2).integers(0,255,(256,256,3),dtype=np.uint8)
        anchors = fit_anchor([dict(label=dict(center=xyz),rgb=torch.from_numpy(image))],cam,"center")
        pred,score = register(np.roll(image,3,axis=1),anchors,cam)
        self.assertGreater(score,.98)
        np.testing.assert_allclose(pred,xyz+[.015,0,0],atol=.0005)

    def test_rotation_is_right_handed(self):
        rot = frame(np.diag([1.,1.,-.7]))
        self.assertAlmostEqual(np.linalg.det(rot),1.)
        np.testing.assert_allclose(rot.T@rot,np.eye(3))

    def test_pose_error_in_degrees(self):
        z = np.zeros(3)
        ref = dict(rot=np.eye(3),center=z,grasp=z,dest=z)
        yaw = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        pred = dict(ref,rot=yaw,points=keypoints(z,yaw))
        self.assertAlmostEqual(errors(pred,ref)["angle_deg"],90.)

    def test_retry_limit_and_ablation(self):
        for arm,count in (("no_retry",0),("full",2)):
            obj = Servo({"prompt":{}},"prompt",arm)
            self.assertEqual(sum(obj.retry() for _ in range(4)),count)

    def test_no_visual_gate(self):
        obj = Servo({"prompt":{}},"prompt","no_visual_gate",object())
        self.assertFalse(obj.need_gate())

    def test_settle_requires_low_velocity(self):
        for arm,expected in (("no_settle","release"),("full","place")):
            obj = Servo({"prompt":{}},"prompt",arm)
            obj.initial = [dict(center=np.zeros(3),dest=np.zeros(3),rot=np.eye(3),
                                grasp=np.zeros(3),drawer=False)]
            obj.pose = obj.initial[0]
            obj.offset = np.zeros(3)
            obj.enter("place")
            obj.last = np.array([0.,0.,.12])
            obj.act(np.array([0.,0.,.052,1.,0.,0.,0.,.02,-.02]))
            self.assertEqual(obj.phase,expected)


class BlindTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(tasks=["suite:1"],blind=[34],arms=["full","no_retry"],
                         budgets={"suite":20},post_steps=10)
        self.reports = {}
        for a in self.plan["arms"]:
            row = dict(task="suite:1",init=34,state="same",instruction="prompt",seed=34034,
                       success=True,stable=True,stage="success",post=[True]*10,steps=20,
                       phases={"settle":10,"lift":10},targets=[{}],attempts=[],
                       gates={},localization=[dict(grasp_mm=1.)])
            self.reports[a] = dict(arm=a,device="cpu",mujoco="sim",lock="abc",episodes=[row])

    def test_strict_split(self):
        self.assertFalse(set(BLIND)&set(TRAIN+DEV+(3,9,21,31,41)))
        self.assertFalse(set(DEV)&set(TRAIN))

    def test_reject_unpaired_state(self):
        validate(self.reports,self.plan,"abc")
        self.reports["full"]["episodes"][0]["state"]="changed"
        with self.assertRaises(ValueError):
            validate(self.reports,self.plan,"abc")

    def test_reject_false_stability(self):
        self.reports["full"]["episodes"][0]["post"][2]=False
        with self.assertRaises(ValueError):
            validate(self.reports,self.plan,"abc")

    def test_reject_missing_and_unlocked(self):
        with self.assertRaises(ValueError):
            validate(self.reports,self.plan,"wrong")
        self.reports["no_retry"]["episodes"].clear()
        with self.assertRaises(ValueError):
            validate(self.reports,self.plan,"abc")
