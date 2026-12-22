import unittest
import numpy as np
from jepa_lab.protocol_v46 import BLIND,CORE,MINE,DEV,NATURAL,arms
from jepa_lab.review_v46 import Review,decision
from jepa_lab.route_v46 import Roadmap,hits
from jepa_lab.v46 import Support


class Tests(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(BLIND)&set((*MINE,DEV,*NATURAL)))
        self.assertEqual(sum(len(arms(i)) for i in BLIND)*40,4960)
        self.assertEqual(len(CORE),7)

    def test_loss(self):
        review = Review()
        x = np.zeros(23)
        x[0] = .03
        review.observe(x,.8)
        x[0] = .065
        self.assertEqual(review.observe(x,.8)[0],"carrying")
        self.assertEqual(review.observe(x,.8)[0],"separated")
        self.assertEqual(decision("separated",.95,-.8,.9,"full"),"override")
        self.assertEqual(decision("separated",.95,-.8,.9,"no_override"),"contact")

    def test_risk(self):
        self.assertEqual(decision("uncertain",.1,.4,.6,"full"),"risk")
        self.assertEqual(decision("uncertain",.1,.4,.6,"no_risk"),"recover")

    def test_contact(self):
        pad = Support()
        a = np.zeros(7)
        a[-1] = -1.
        self.assertEqual(pad.step(a,"release",np.zeros(3),.01,.7,2.,False)[-1],1.)
        self.assertEqual(pad.step(a,"release",np.zeros(3),.01,.7,2.,False)[-1],-1.)

    def test_tunneling(self):
        self.assertTrue(hits(np.array([[-1.,0,0]]),np.array([[1.,0,0]]),
                             np.zeros((1,3)),np.full((1,3),.001))[0])

    def test_route(self):
        plan = Roadmap(np.eye(3),np.array([-.21,-.35,0]),False)
        start = np.array([.13,-.3,.05])
        route = plan.route(start)
        self.assertGreater(len(route),1)
        path = np.array([start,*route])
        self.assertFalse(plan.collisions(path[:-1],path[1:]).any())
        self.assertFalse(plan.closing(path[-1:])[0])
        self.assertFalse(plan.route(np.array([.12,0.,0.])))
