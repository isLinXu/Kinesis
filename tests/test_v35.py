import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from benchmarks.run_v35 import perturb, measure
from benchmarks.edge_v35 import safe_register
from benchmarks.summarize_v35 import validate, paired
from jepa_lab.ground_v35 import segment
from jepa_lab.protocol_v35 import SUITES, ARMS, TRAIN, BLIND, DEV, HOLDOUT
from jepa_lab.spatial_v34 import project
from jepa_lab.track_v35 import assignment, triangulate, visual_increment, stability, Track


class VisionTests(unittest.TestCase):
    def setUp(self):
        self.cams = [dict(origin=np.array([x,0.,0.]),rot=np.eye(3),f=200.) for x in (-.2,.2)]
        self.center = np.array([.01,.04,.9])

    def test_edge_fallback(self):
        anchor = dict(uv=np.array([[255.,128.]]),xyz=self.center[None],offset=0.,
                      patches=[np.zeros((25,25,3),np.uint8)])
        pos,score = safe_register(np.zeros((256,256,3),np.uint8),anchor,self.cams[0])
        np.testing.assert_allclose(pos,self.center)
        self.assertEqual(score,0.)

    def test_box_segmentation(self):
        im = np.zeros((64,64,3),np.uint8)
        im[20:40,20:40] = [255,0,0]
        mask = segment(im,[12,12,48,48])
        self.assertEqual(mask.sum(),400)
        self.assertFalse(segment(im,[-20,-5,1,1]).any())

    def test_triangulation(self):
        uv = [project(self.center,c) for c in self.cams]
        np.testing.assert_allclose(triangulate(self.cams,uv,np.zeros(3),0),self.center,atol=1e-8)

    def test_local_rotation_and_translation(self):
        cam = self.cams[0]
        uv = project(self.center,cam)+np.array([[-5.,4.],[2.,-3.],[6.,5.]])
        offsets = np.c_[(uv-project(self.center,cam))*.9/200,np.zeros(3)]
        twist = np.array([1.,-2.,3.,4.,5.,-6.])*1e-5
        after = project(Rotation.from_rotvec(twist[3:]).apply(offsets)+self.center+twist[:3],cam)
        A,b = visual_increment(cam,self.center,uv,after)
        np.testing.assert_allclose(A@twist,b,atol=1e-6)

    def test_identity_crossing_and_missing(self):
        a,b = np.eye(2)
        dets = [dict(label="cup",appearance=h,uv=uv,score=.8)
                for h,uv in [(b,20.),(a,22.)]]
        pairs = assignment(["cup"]*3,[20.,22.,200.],[a,b,b],dets)
        self.assertEqual(pairs,{0:1,1:0})
        self.assertEqual(assignment(["cup"],[20.],[a],[]),{})

    def test_occluded_grasp_prior(self):
        frames = [np.zeros((256,256,3),np.uint8)]*2
        t = Track(dict(center=self.center,rot=np.eye(3)),frames,self.cams,[None,None])
        p = np.r_[self.center,0.,0.,0.,1.,0.,0.]
        t.update(frames,p,False,1)
        q = p.copy()
        q[1] += .01
        t.update(frames,q,True,2)
        np.testing.assert_allclose(t.pos,q[:3])
        self.assertEqual(t.lost,2)
        self.assertLess(stability(t,t.pos,1.),1.)
        self.assertEqual(stability(t,t.pos,0.),0.)
        self.assertAlmostEqual(measure([t],[dict(center=self.center,rot=np.eye(3))])[0][0],10.)

    def test_repeatable_corruption(self):
        image = np.full((128,128,3),255,np.uint8)
        a,b = [perturb(image,np.random.default_rng(9)) for _ in range(2)]
        np.testing.assert_array_equal(a,b)
        self.assertTrue((a[47:63,53:75]==92).all())
        self.assertTrue((image==255).all())


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.suite = SUITES[0]
        self.rows = [dict(task=f"{self.suite}:{t}",init=i,arm=a,seed=35000+i,state=str(i),
                          known=t not in HOLDOUT[self.suite],instruction=str(t),
                          success=False,stable=False,post=[],steps=220,forecast=None,inspections=[],
                          counts=dict(checks=0,waits=0,reanchors=0,detections=0),flow_updates=0)
                     for t in range(10) for i in BLIND for a in (ARMS if i==BLIND[0] else ("full",))]

    def test_complete_split(self):
        self.assertFalse(set(BLIND)&{*TRAIN,DEV})
        self.assertEqual(sum(map(len,HOLDOUT.values())),8)
        self.assertEqual(len(validate(self.suite,self.rows)),80)

    def test_reject_invalid_pairs(self):
        for patch in [dict(state="wrong"),dict(stable=True),dict(seed=0),dict(known=False),
                      dict(steps=221),dict(arm="full"),dict(success=True)]:
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                validate(self.suite,[self.rows[0],dict(self.rows[1],**patch),*self.rows[2:]])
        with self.assertRaises(ValueError):
            validate(self.suite,self.rows[:-1])

    def test_paired_direction(self):
        row = dict(self.rows[0],slots=1,goals=1,retries=0,gates={},initial=[[0,0]],windows=1,
                   error=[0,0],moving=0,identity=None)
        stats = paired([row],{row["task"]:dict(row,success=True)})
        self.assertEqual(stats["success_vs_full"]["losses"],1)
        self.assertEqual(stats["stable_vs_full"]["losses"],0)
