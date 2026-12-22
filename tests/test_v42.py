import unittest
import numpy as np
import torch
from benchmarks.tips_v42 import side,DropAudit
from jepa_lab.volume_v42 import Cavity
from jepa_lab.contact_v42 import select
from jepa_lab.protocol_v42 import MINE,DEV,BLIND,arms,seed,SUITES


class Tests(unittest.TestCase):
    def test_loads(self):
        self.assertEqual(side("gripper0_leftfinger"),0)
        self.assertEqual(side("gripper0_finger_joint2_tip"),1)
        self.assertIsNone(side("robot0_link1"))

    def test_loss(self):
        x = DropAudit()
        for t in range(2):
            x.step(t,"carry",[2,3],np.zeros(3))
        x.step(2,"carry",[0,0],np.ones(3))
        self.assertIsNone(x.drop)
        x.step(3,"carry",[0,0],np.zeros(3))
        self.assertIsNone(x.drop)
        x.step(4,"retry",[0,0],np.ones(3))
        self.assertEqual(x.drop,4)
        for t in (5,6):
            x.step(t,"lift",[2,2],np.zeros(3))
        self.assertEqual(x.reacquired,6)

    def test_no_false_drop(self):
        for phase,high in (("carry",False),("release",True)):
            x = DropAudit()
            for t in (0,1):
                x.step(t,"lift",[4,4],np.zeros(3),high)
            for t in (2,3):
                x.step(t,phase,[0,0],np.ones(3))
            self.assertIsNone(x.drop)

    def test_gate(self):
        q = torch.tensor([[0.,1.,0.],[0.,.6,0.],[0.,-.05,0.]])
        self.assertEqual(select(q),(1,0))
        self.assertEqual(select(q,True),(1,1))
        q[:,1] = .04
        self.assertEqual(select(q),(1,1))

    def test_geometry(self):
        box = Cavity(np.zeros(3),np.array([1.,1.,0.]),True)
        np.testing.assert_allclose(box.axes@box.axes.T,np.eye(3),atol=1e-6)
        self.assertGreater(box.clearance(box.target).min(),0)
        self.assertLess(box.clearance(box.target+[0,0,.09]).min(),0)
        self.assertGreater(box.correction(np.zeros(3))@box.axes[1],0)
        self.assertAlmostEqual(box.correction(box.axes[0])@box.axes[1],0)

    def test_split(self):
        seeds = [seed(b,s,i)+k for b in (*MINE,DEV,*BLIND) for s in SUITES
                 for i in range(10) for k in range(30)]
        self.assertEqual(len(set(seeds)),len(seeds))
        self.assertEqual(sum(len(arms(b)) for b in BLIND)*40,2560)
