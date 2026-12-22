import unittest
import numpy as np
from jepa_lab.protocol_v43 import MINE,DEV,BLIND,arms
from jepa_lab.v43 import Observer,authorize
from jepa_lab.recovery_v43 import refine
from jepa_lab.value_v43 import tables,estimate
from jepa_lab.train_v43 import reward


class RecoveryTests(unittest.TestCase):
    def test_history(self):
        obs = Observer()
        held = [.035,0,.8,0,.03]
        lost = [.073,.038,.05,0,.09]
        self.assertEqual(obs.update(lost,1.),(False,False))
        self.assertEqual(obs.update(held,.4),(True,False))
        self.assertEqual(obs.update(lost,.4),(True,False))
        self.assertEqual(obs.update(held,0.),(False,False))
        self.assertEqual(obs.update(lost,.4),(True,False))
        self.assertEqual(obs.update(lost,.4),(True,True))

    def test_gain_veto(self):
        self.assertFalse(authorize(True,False,.5,.01,"full"))
        self.assertFalse(authorize(True,True,.1,.3,"full"))
        self.assertTrue(authorize(True,True,.1,.03,"full"))
        self.assertTrue(authorize(True,True,-.3,.03,"no_benefit"))
        self.assertFalse(authorize(False,True,.1,.03,"no_confirmation"))

    def test_support(self):
        x = np.zeros(12)
        tab = tables({"a":[(x,.5)]})["a"]
        self.assertGreater(estimate(tab,x)[0],.3)
        self.assertEqual(estimate(tab,x+100)[0],0.)
        self.assertGreater(estimate(tab,x+100)[1],estimate(tab,x)[1])

    def test_stability(self):
        run = dict(first=True,checks=[[True]]*10,distance=None,steps=180)
        self.assertGreater(reward(run,0),reward(dict(run,checks=[[False]]*10),0))

    def test_insertion(self):
        pose = dict(dest=np.array([.5,0,0]),center=np.zeros(3))
        a = np.array([.5,0,0,0,0,0,1])
        near,far = [refine(a,"insert",1,np.array([.3,y,0]),pose,np.zeros(3)) for y in (0,.15)]
        self.assertGreater(near[0],far[0])
        self.assertLess(far[1],0)
        self.assertEqual(far[-1],1)

    def test_split(self):
        self.assertFalse(set((*MINE,DEV)) & set(BLIND))
        self.assertEqual(sum(len(arms(s)) for s in BLIND)*40,2480)
