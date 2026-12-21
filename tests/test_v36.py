import unittest
import numpy as np
import torch

from benchmarks.run_v36 import blackout
from benchmarks.summarize_v36 import validate, contrast, scoring
from jepa_lab.protocol_v36 import SUITES, TRAIN, BLIND, DEV, HOLDOUT, ARMS
from jepa_lab.spatial_v34 import project
from jepa_lab.spatial_v36 import encoder, candidates, probability, risk_features, NAMES
from jepa_lab.v36 import recover
from jepa_lab.train_v36 import fit_risk


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.cam = dict(rot=np.eye(3),origin=np.zeros(3),f=200.)
        self.xyz = np.array([.0025,.0025,1.])

    def test_heatmap_size(self):
        with torch.no_grad():
            result = encoder().eval()(torch.zeros(1,3,256,256))
        self.assertEqual(result.shape,(1,len(NAMES),64,64))

    def test_multiview_peak(self):
        maps = np.zeros((2,len(NAMES),64,64),np.float32)
        maps[:,0,32,32] = .8
        maps[0,0,40,40] = .95
        options = candidates(maps,NAMES[0],[self.cam]*2,1.)
        np.testing.assert_allclose(options[0][1],self.xyz)
        self.assertEqual(candidates(maps,"unknown",[self.cam]*2,1.),[])

    def test_occluded_and_competing_instances(self):
        crop = np.random.default_rng(99).integers(0,255,(21,21,3),dtype=np.uint8)
        im = np.zeros((256,256,3),np.uint8)
        memory = [[crop],[crop]]
        expected = [self.xyz,self.xyz+[.1,0,0]]
        self.assertEqual(recover([im],[self.cam],memory,expected),[None,None])
        im[118:139,118:139] = crop
        found = recover([im],[self.cam],memory,expected)
        np.testing.assert_allclose(found[0],self.xyz)
        self.assertIsNone(found[1])
        im[118:139,138:159] = crop
        im[118:139,118:139] = crop
        found = recover([im],[self.cam],memory,expected)
        np.testing.assert_allclose(project(found[1],self.cam),[148,128])


class ReleaseTests(unittest.TestCase):
    def test_release_supervision_uses_only_pre_open_features(self):
        rows = []
        for i in range(24):
            p = np.zeros((5,9))
            p[:,0] = i/200
            rows.append(dict(language="bowl",dest=np.zeros(3),offset=np.zeros(3),p=p,
                             post=[False]*5+[i<12]*5,after=[i]*10))
        first = fit_risk(rows)
        for row in rows:
            row["after"] = None
        second = fit_risk(rows)
        np.testing.assert_allclose(first["weights"],second["weights"])
        def score(row):
            return probability(first,risk_features(row["p"],row["dest"],row["offset"],row["language"]))
        self.assertGreater(score(rows[0]),score(rows[-1]))
        self.assertEqual(scoring([])["n"],0)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.s = SUITES[0]
        self.rows = [dict(task=f"{self.s}:{t}",init=i,arm=a,state=str(i),rgb=str(i),settled=str(i),
                          seed=36000+i,known=t not in HOLDOUT[self.s],instruction=str(t),steps=220,
                          post=[],success=False,stable=False,terminal=None,probes=[],
                          masked=sum(blackout(k,a) for k in range(210)),
                          counts=dict(recovered=0,associations=0,stage_retry=0,revisit=0,risk_hold=0,spatial=0))
                     for t in range(10) for i in BLIND for a in (ARMS if i==BLIND[0] else ("full",))]

    def test_full_split(self):
        self.assertFalse(set(BLIND)&{*TRAIN,DEV,34,37,38,39,42,43,46,47,48})
        self.assertEqual(len(validate(self.s,self.rows)),100)

    def test_corruption_window(self):
        for arm in ("occlusion","occluded_no_memory"):
            self.assertEqual(sum(blackout(t,arm) for t in range(220)),36)
            self.assertFalse(blackout(48,arm))
        self.assertFalse(blackout(35,"full"))

    def test_reject_mismatches(self):
        for patch in [dict(rgb="x"),dict(settled="x"),dict(masked=2),dict(success=True),
                      dict(arm="full"),dict(counts=dict(spatial=1)),dict(probes=[[1.5,True]])]:
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                validate(self.s,[self.rows[0],dict(self.rows[1],**patch),*self.rows[2:]])
        with self.assertRaises(ValueError):
            validate(self.s,self.rows[:-1])

    def test_direction(self):
        rows = [dict(task="a",stable=True)]
        result = contrast(rows,{"a":{"stable":False}},"stable")
        self.assertEqual((result["gains"],result["losses"]),(1,0))
