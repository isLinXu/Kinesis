import unittest
import torch

from benchmarks.v31_diagnostics import failure_stage, finger_side
from benchmarks.summarize_v31 import validate
from jepa_lab.train_v31 import windows
from jepa_lab.v31 import candidates, select, ControlHeads, action_loss


class V31Tests(unittest.TestCase):
    def test_panda_pads_are_independent_child_bodies(self):
        for body in ("gripper0_leftfinger", "gripper0_finger_joint1_tip"):
            self.assertEqual(finger_side(body), "left")
        for body in ("gripper0_rightfinger", "gripper0_finger_joint2_tip"):
            self.assertEqual(finger_side(body), "right")
        self.assertEqual(finger_side("gripper0_right_gripper"), "")

    def test_windows_stop_before_terminal_placeholder(self):
        p = torch.zeros(6, 9)
        p[:, 0] = torch.arange(6)*.01
        p[4, 7:9] = torch.tensor([.02,-.02])
        seq = torch.arange(6.)[:,None].expand(-1,7)
        a,y = windows(dict(proprio=p, actions=seq))
        self.assertEqual(a[:, :, 0].tolist(), [[0,1,2,3],[1,2,3,4]])
        torch.testing.assert_close(y[0],torch.tensor([.8,0.,0.,.5]))
        with self.assertRaises(ValueError):
            windows(dict(proprio=p[:4], actions=seq[:4]))

    def test_mpc_retains_rotation_and_grip(self):
        a = torch.ones(1,4,7)
        plans = candidates(a)
        self.assertEqual(plans.shape,(9,4,7))
        self.assertTrue((plans.abs()<=1).all())
        self.assertTrue((plans[...,3:]==a[...,3:]).all())
        torch.testing.assert_close(plans[:1],a)
        goal = torch.zeros(1,4)
        pred = torch.ones(9,4)
        pred[1] = 0.
        self.assertEqual(select(plans,pred,goal),1)
        pred[0] = .001
        self.assertEqual(select(plans,pred,goal),0)
        pred[2] = float("nan")
        self.assertEqual(select(plans,pred,goal),0)

    def test_supervision_reaches_shared_features(self):
        net = ControlHeads()
        x = torch.randn(3,1170)
        h = net.context(x)
        a = net.policy(h)
        self.assertEqual(set(a[...,6].unique().tolist())-{-1.,1.},set())
        dz = torch.randn(3,384)
        endpoint = net.predict(h,a,dz)
        self.assertTrue(((endpoint[:,3]>=0)&(endpoint[:,3]<=1)).all())
        loss = action_loss(net.inverse(torch.cat([h,dz],1)),a).mean() + endpoint.square().mean()
        loss.backward()
        for layer in (net.context,net.forward_model,net.inverse):
            self.assertGreater(layer[0].weight.grad.norm(),0.)

    def test_diagnosis(self):
        t = dict(drawer=False,contact_steps=0,grasp_steps=0,lift_m=0.)
        self.assertEqual(failure_stage([t],False),"no_finger_contact")
        t.update(contact_steps=1)
        self.assertEqual(failure_stage([t],False),"contact_without_bilateral_grasp")
        t.update(grasp_steps=1)
        self.assertEqual(failure_stage([t],False),"grasp_without_lift")
        t.update(lift_m=.05)
        self.assertEqual(failure_stage([t],False),"lift_without_completion")
        self.assertEqual(failure_stage([t,t],False),"multi_object_incomplete")
        self.assertEqual(failure_stage([t],True),"success")
        self.assertEqual(failure_stage([dict(drawer=True,travel_m=.02)],False),"drawer_partial")

    def test_cannot_report_partial_benchmark(self):
        with self.assertRaises(ValueError):
            validate([])
