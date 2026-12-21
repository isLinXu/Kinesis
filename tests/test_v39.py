import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from jepa_lab.protocol_v39 import FOCUS, HOLDOUT, MINE, DEV, BLIND, SUITES, arms, seed
from jepa_lab.uncertainty_v39 import permit
from jepa_lab.mechanisms_v39 import clamp_axis, hinge_step, consensus
from benchmarks.summarize_v39 import paired, validate, calibration


class ControlTests(unittest.TestCase):
    def test_consensus(self):
        x = np.zeros(3)
        self.assertIsNone(consensus(x,None))
        self.assertIsNone(consensus(x,x+.03))
        np.testing.assert_allclose(consensus(x,x+.01),x+.006)

    def test_contact_frame(self):
        z = np.array([0.,0.,1.])
        x = np.array([1.,0.,0.])
        np.testing.assert_allclose(clamp_axis(-x,x,z),z*.16)
        np.testing.assert_allclose(clamp_axis(x+z,x,x),.8*x)
        np.testing.assert_allclose(hinge_step(np.ones(3),x,x,np.zeros(3),z,x),[0,.8,0])

    def test_gate(self):
        gains = torch.full((3,),.003)
        self.assertTrue(permit(gains,1.,2.,False))
        self.assertFalse(permit(gains,1.,2.,True))
        self.assertFalse(permit(gains,2.1,2.,False))
        self.assertFalse(permit(torch.tensor([.03,.03,-.001]),1.,2.,False))
        self.assertFalse(permit(torch.tensor([.03,.001,.001]),1.,2.,False))

    def test_calibration(self):
        result = calibration([dict(calibration=[[.1,2],[2.,6],[3.,8]])],1.)
        self.assertEqual(result["high"],dict(n=2,error_mm=7.))

    def test_task_pairs(self):
        def row(t,i,y):
            return dict(task=t,init=i,success=y)
        p = [(row(t,i,t==0),row(t,i,False)) for t in range(2) for i in BLIND]
        d = paired(p,"success")
        self.assertEqual((d["gained"],d["delta"],d["p"]),(4,.5,.125))
        self.assertEqual(d["ci95"],[0.,1.])
        with self.assertRaises(ValueError):
            paired([(row(0,0,True),row(1,0,False))],"success")


class BlindTests(unittest.TestCase):
    def test_streams(self):
        self.assertTrue(all(not set(ids)&set(HOLDOUT[s]) for s,ids in FOCUS.items()))
        streams = (*MINE,DEV,*BLIND)
        seeds = [seed(k,s,t)+a for k in streams for s in SUITES for t in range(10) for a in range(30)]
        self.assertEqual(len(seeds),len(set(seeds)))

    def setUp(self):
        self.s = SUITES[0]
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        def path(s,i):
            return Path(folder.name)/f"{s}_{i}.json"
        self.rows = []
        for i in range(10):
            starts = []
            for k in BLIND:
                key = seed(k,self.s,i)
                starts.append(dict(seed=key,stream=k,sha=str(key)))
                for a in arms(k):
                    self.rows.append(dict(task=f"{self.s}:{i}",init=k,arm=a,instruction=str(i),
                        known=i not in HOLDOUT[self.s],state=str(key),seed=key,settled=str(key),
                        rgb=str(key),steps=220,success=False,stable=False,post=[],events=[],
                        forced=0,trigger=None,probes=[],scores=[],decisions=[],specialized=False,
                        uncertainty=[],calibration=[],counts=dict(proposed=0,rejected=0,macro_rejected=0,axis=0,scans=0,
                                    consensus=0,stage_return=0,second_pass=0,mpc_calls=0,macro_calls=0,mpc_change=0,veto=0,verified=0,
                                    failed_checks=0,budget_checks=0,skill_steps=0)))
            path(self.s,i).write_text(json.dumps(dict(episodes=starts)))
        context = patch("benchmarks.summarize_v39.path_for",path)
        context.start()
        self.addCleanup(context.stop)

    def test_paired(self):
        self.assertEqual(len(validate(self.s,self.rows)),170)
        for replacement in [dict(state="x"),dict(seed=0),dict(steps=500),dict(trigger=99),
                            dict(rgb="x"),dict(success=True),dict(scores=[[.3,True,6,1]])]:
            with self.subTest(replacement=replacement),self.assertRaises(ValueError):
                validate(self.s,[dict(self.rows[0],**replacement),*self.rows[1:]])

    def test_ablation(self):
        row = next(x for x in self.rows if x["arm"]=="no_mpc")
        row["counts"]["macro_calls"]=1
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)

    def test_intervention_mismatch(self):
        for mode,key in [("slip_no_mpc","macro_calls"),("no_axis","axis"),
                         ("slip_no_recovery","scans"),("full","proposed")]:
            row = next(x for x in self.rows if x["arm"]==mode)
            row["counts"][key] = 1
            with self.assertRaises(ValueError):
                validate(self.s,self.rows)
            row["counts"][key] = 0
        with self.assertRaises(ValueError):
            validate(self.s,self.rows[:-1])
