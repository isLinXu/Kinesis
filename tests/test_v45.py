import unittest
import numpy as np
from jepa_lab.protocol_v45 import BLIND,CORE,MINE,DEV,arms
from jepa_lab.collision_v45 import sweep,plan,door
from jepa_lab.v45 import authorize,fine_action
from jepa_lab.evidence_v45 import assess


class Tests(unittest.TestCase):
    def test_matched_interval_keeps_each_retained_start(self):
        from benchmarks.summarize_v45 import paired

        # One task wins twice; three others each have only one matched start, a loss.
        def row(t,i,y):
            return dict(task=t,init=i,stable=y)
        pairs = [(row(t,i,t==0),row(t,i,t!=0)) for t in range(4) for i in range(2 if t==0 else 1)]
        d = paired(pairs,"stable")
        self.assertEqual((d["n"],d["gained"],d["lost"],d["delta"]),(5,2,3,-.2))
        # The upper percentile draws the winning task three times: six wins and one loss.
        self.assertEqual(d["ci95"],[-1.,5/7])

    def test_split(self):
        self.assertFalse(set(BLIND)&set((*MINE,DEV)))
        self.assertEqual(sum(len(arms(i)) for i in BLIND)*40,4320)
        self.assertTrue(all(set(CORE)<=set(arms(i)) for i in BLIND))
        self.assertIn("combo",CORE)

    def test_sweep(self):
        c = np.zeros((1,3))
        h = np.full((1,3),.1)
        result = sweep(np.array([-1.,0,0]),np.array([[1.,0,0],[-.2,0,0],[0.,1.,0]]),c,h)
        np.testing.assert_array_equal(result,[True,False,False])
        self.assertFalse(sweep(np.array([-.2,.3,0]),np.array([[.2,.3,0]]),c,h)[0])

    def test_gate(self):
        self.assertFalse(authorize(.9,.5,.03,"full"))
        self.assertFalse(authorize(.1,-.1,.03,"full"))
        self.assertTrue(authorize(.1,.1,.03,"full"))
        self.assertTrue(authorize(.1,-.1,.03,"no_benefit"))

    def test_calibration(self):
        unit = [[0.],[1.],[1.],0.]
        value = [[0.,0.],[1.,1.],[0.,1.],0.]
        p,v = assess([unit,unit,value,-.2],np.zeros(1))
        self.assertAlmostEqual(p,.5)
        self.assertAlmostEqual(v,.3)

    def test_door(self):
        np.testing.assert_allclose(door(-1.)@door(-1.).T,np.eye(3),atol=1e-10)
        a,log = plan(np.array([.118,0,0]),np.zeros(3),np.array([-.2,-.3,0]),
                     np.eye(3),np.ones(7),0)
        self.assertTrue(log[2])
        self.assertLessEqual(a[1],0.)
        self.assertEqual(a[-1],1.)

    def test_precision(self):
        for name in ("book","wine bottle"):
            a = np.array([.2,.2,-.4,.1,0,0,1.])
            reduced = fine_action(a,name,"place",34,np.ones(3)*.003)
            self.assertGreater(reduced[2],a[2])
            self.assertEqual(reduced[-1],1.)
