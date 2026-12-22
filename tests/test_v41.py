import unittest
import numpy as np
import torch
from benchmarks.wrench_v41 import transform
from jepa_lab.v41 import decision
from jepa_lab.contact_v41 import Physics, family
from jepa_lab.contact_v40 import DIM
from jepa_lab.train_v41 import threshold, transitions
from jepa_lab.protocol_v41 import MINE, DEV, BLIND, SUITES, arms, seed


class Tests(unittest.TestCase):
    def test_wrench(self):
        raw = np.array([0.,2.,0.,0.,0.,.1])
        lever = np.array([.2,0.,0.])
        basis = np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        local = transform(raw,np.eye(3),lever,-1,basis)
        np.testing.assert_allclose(local,[-2,0,0,0,0,-.5])

    def test_mechanism(self):
        self.assertEqual(family("close microwave","close"),"door")
        self.assertEqual(family("microwave","in"),"cavity")
        self.assertEqual(threshold([(.4,False)]),.35)
        self.assertLessEqual(threshold([(.05,False),(.21,True)]),.21)
        self.assertFalse(decision("drawer_in",.1,.35,None,.05,0))
        self.assertTrue(decision("drawer_in",.1,.35,.88,.05,0))
        self.assertFalse(decision("cavity",.1,.35,.88,.23,0))
        self.assertFalse(decision("knob",.1,.35,.88,.01,0))

    def test_trajectory(self):
        r = dict(op="in",j=0,x=[0.]*DIM,quat=[0.]*4,wrench=[0.]*6,phase="release",
                 touch=0,grip=0,after=True,before=False,k=0,a=[0.]*7,forced=False)
        ep = dict(rows=[r,dict(r,forced=True)],language="microwave",final=[True],
                  tail=[[False]]+[[True]]*9,stable=False)
        first,last = transitions(ep)
        self.assertEqual(first[2][-2],0)
        self.assertEqual(first[6],0)
        self.assertEqual(last[7],0)

    def test_prediction(self):
        m = Physics()
        x = torch.zeros(3,DIM+4)
        self.assertEqual(m(x,torch.zeros(3,7)).shape,(3,8))
        self.assertEqual(m.values(x).shape,(3,3))

    def test_resets(self):
        all_seeds = [seed(b,s,t)+i for b in (*MINE,DEV,*BLIND) for s in SUITES
                     for t in range(10) for i in range(30)]
        self.assertEqual(len(set(all_seeds)),len(all_seeds))
        self.assertEqual(sum(len(arms(b)) for b in BLIND)*40,1240)
