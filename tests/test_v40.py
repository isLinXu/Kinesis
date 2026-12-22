import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import torch
from jepa_lab.protocol_v40 import FOCUS,HOLDOUT,MINE,DEV,BLIND,SUITES,arms,seed
from jepa_lab.contact_v40 import Axis,Contact,DIM
from jepa_lab.v40 import prerequisite,verified
from jepa_lab.train_v40 import transitions,reward
from benchmarks.summarize_v40 import validate,force_errors


class ContactTests(unittest.TestCase):
    def test_line(self):
        axis = Axis()
        prior = np.array([1.,0.,0.])
        for t in range(12):
            self.assertIsNone(axis.update(prior,prior,False))
        axis = Axis()
        for t in range(12):
            estimate = axis.update(t*np.array([.005,.001,0]),prior,False)
        self.assertGreater(estimate[1],0)
        self.assertAlmostEqual(np.linalg.norm(estimate),1)

    def test_hinge(self):
        axis = Axis()
        for t in np.linspace(0,1.6,15):
            estimate = axis.update(.1*np.array([np.cos(t),np.sin(t),.2*np.sin(t)]),
                                   np.array([0.,0.,1.]),True)
        self.assertLess(estimate[1],0)
        self.assertGreater(estimate[2],.98)

    def test_requirements(self):
        self.assertTrue(prerequisite("in","close"))
        self.assertTrue(prerequisite("turnon","on"))
        self.assertFalse(prerequisite("on","on"))
        self.assertFalse(verified("in",.99,.9,0.,False))
        self.assertFalse(verified("turnon",.1,.8,0.,True))
        self.assertTrue(verified("open",.2,.2,.09,False))

    def test_force(self):
        model = Contact().eval()
        with torch.no_grad():
            f,*probs = model.predict(torch.zeros(DIM),np.zeros(7))
        self.assertGreaterEqual(f,0)
        self.assertTrue(all(0<=v<=1 for v in probs))
        probes = force_errors([dict(forces=[[0.,0.],[1.,3.]])])
        self.assertEqual(probes["loaded"]["mae_N"],2.)

    def test_failure_and_override(self):
        row = dict(x=[0.]*DIM,a=[0.]*7,phase="carry",k=0,j=0,force=0,
                   grip=1,touch=0,support=0,before=False,after=False,forced=False)
        self.assertLess(reward(row,True,False),reward(dict(row,touch=1),True,False))
        ep = dict(rows=[row,dict(row,forced=True)],stable=False,final=[False])
        start,stop = transitions(ep)
        self.assertEqual(start[-2],0)
        self.assertEqual(stop[-1],0)
        self.assertLess(stop[4],0)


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
                        forces=[],preconditions=[],required_truth=[],uncertainty=[],calibration=[],counts=dict(denied=0,prechecks=0,stage_retry40=0,axis_fit=0,brake40=0,
                                    recover40=0,force_limit=0,rl_changes=0,settle40=0,fallback40=0,proposed=0,rejected=0,macro_rejected=0,axis=0,scans=0,
                                    consensus=0,stage_return=0,second_pass=0,mpc_calls=0,macro_calls=0,mpc_change=0,veto=0,verified=0,
                                    failed_checks=0,budget_checks=0,skill_steps=0)))
            path(self.s,i).write_text(json.dumps(dict(episodes=starts)))
        context = patch("benchmarks.summarize_v40.path_for",path)
        context.start()
        self.addCleanup(context.stop)

    def test_paired(self):
        self.assertEqual(len(validate(self.s,self.rows)),240)
        for replacement in [dict(state="x"),dict(seed=0),dict(steps=500),dict(trigger=99),
                            dict(rgb="x"),dict(success=True),dict(scores=[[.3,True,6,1]])]:
            with self.subTest(replacement=replacement),self.assertRaises(ValueError):
                validate(self.s,[dict(self.rows[0],**replacement),*self.rows[1:]])

    def test_ablation(self):
        row = next(x for x in self.rows if x["arm"]=="no_rl")
        row["counts"]["rl_changes"]=1
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)

    def test_intervention_mismatch(self):
        for mode,key in [("slip_no_force","force_limit"),("no_axis","axis_fit"),
                         ("slip_no_recovery","brake40"),("full","proposed")]:
            row = next(x for x in self.rows if x["arm"]==mode)
            row["counts"][key] = 1
            with self.assertRaises(ValueError):
                validate(self.s,self.rows)
            row["counts"][key] = 0
        with self.assertRaises(ValueError):
            validate(self.s,self.rows[:-1])
