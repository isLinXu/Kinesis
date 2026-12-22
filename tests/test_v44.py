import unittest
import numpy as np
from jepa_lab.lifecycle_v44 import Grasp,approve,gain
from jepa_lab.v44 import approach,release,Lifecycle
from jepa_lab.volume_v42 import Cavity
from jepa_lab.protocol_v44 import BLIND,MINE,DEV,arms,CORE


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.g = Grasp()

    def step(self,w,g=.8,d=.02,lift=True):
        return self.g.observe(np.array([w,0,g,.3,d]+[0]*7),lift)

    def test_empty(self):
        for i in range(12):
            self.step(.001,.05)
        self.assertIsNone(self.g.anchor)
        self.assertEqual(self.g.state,"empty")

    def test_history(self):
        self.step(.03)
        self.step(.03)
        self.assertEqual(self.g.state,"held")
        self.step(.038)
        self.step(.041,lift=False)
        self.assertEqual(self.g.state,"sliding")
        self.step(.07,.1,.07,False)
        self.assertNotEqual(self.g.state,"lost")
        self.step(.07,.1,.07,False)
        self.assertEqual(self.g.state,"lost")

    def test_lift_loss(self):
        for w in (.03,.03,.03):
            self.step(w)
        self.step(.001,.03,.065)
        self.step(.001,.03,.065)
        self.assertEqual(self.g.state,"lost")

    def test_gate(self):
        x = np.zeros(16)
        self.assertFalse(approve(*gain((np.zeros((4,16)),-np.ones(4)),x)))
        self.assertTrue(approve(*gain((np.zeros((4,16)),np.ones(4)),x)))
        self.assertTrue(approve(0.,1.,0.))

    def test_release(self):
        self.assertFalse(release("book in caddy","in",.5))
        self.assertTrue(release("put moka pot on stove","on",-.01))

    def test_box(self):
        box = Cavity(np.array([0.,-1.,0.]),np.zeros(3),True)
        a = np.array([0.,.2,0.,0.,0.,0.,1.])
        safe,tight = approach(box,np.array([.09,-.1,0]),a,0.)
        self.assertTrue(tight)
        self.assertLessEqual(safe[1],0.)
        self.assertLess(safe[0],0.)
        self.assertEqual(approach(box,np.zeros(3),a,31.)[0][1],0.)
        self.assertGreater(approach(box,np.array([0.,-.08,0.]),a,0.)[0][1],.2)

    def test_protocol(self):
        self.assertFalse(set(BLIND)&set((*MINE,DEV)))
        self.assertEqual(sum(len(arms(i))*40 for i in BLIND),3200)
        self.assertEqual(len(CORE),4)
