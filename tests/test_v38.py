import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from jepa_lab.models_v38 import state,World
from jepa_lab.protocol_v38 import BLIND,DEV,STREAMS,TRAIN,HOLDOUT,SUITES,ARMS,seed
from jepa_lab.v38 import allocation,loss_evidence,plan
from jepa_lab.train_v38 import label
from benchmarks.summarize_v38 import validate


class ControllerTests(unittest.TestCase):
    def test_consistency(self):
        self.assertFalse(loss_evidence(.069,.068,.98,.003,.04))
        self.assertFalse(loss_evidence(.062,.045,.96,.003,.04))
        self.assertTrue(loss_evidence(.074,.042,.40,.04,.1))
        self.assertTrue(loss_evidence(.002,.042,.02,.06,.9))
        self.assertFalse(loss_evidence(.002,.042,.97,.06,.9))

    def test_budget(self):
        self.assertEqual(allocation(180,[112],.5,1),180)
        self.assertEqual(allocation(0,[32,45],0,1),0)
        self.assertEqual(allocation(200,[100,100],0,1),100)
        self.assertGreater(allocation(200,[100,100],.9,1),100)
        self.assertLess(allocation(200,[100,100],0,1),allocation(200,[100,100],0,1.4))

    @torch.no_grad()
    def test_world_action_conditioning(self):
        torch.manual_seed(3)
        world = World().eval()
        z = np.zeros(3)
        p = np.arange(9)/100
        x = torch.tensor(state(p,p,z,z,z,"transit","in"),dtype=torch.float32)
        batch = x.repeat(2,1)
        u = torch.stack([torch.ones(7),-torch.ones(7)])
        nxt = world.rollout(batch,u)
        self.assertFalse(torch.allclose(nxt[0],nxt[1]))
        torch.testing.assert_close(nxt[:,:3]-nxt[:,3:6],batch[:,:3]-batch[:,3:6])
        gain,cost = plan(world,x,np.zeros((4,7)),np.zeros((4,3)),0)
        self.assertTrue(np.isfinite(cost))
        self.assertLessEqual(gain,1.18)
        self.assertGreater(gain,.67)

    def test_failure_labels(self):
        r = dict(complete=False,phase="carry",touch=[0,0])
        g = dict(op="on",final=False)
        self.assertEqual(label(r,g,False),1)
        self.assertEqual(label(r,g,True),2)
        self.assertEqual(label(dict(r,phase="release"),g,True),3)
        self.assertEqual(label(dict(r,phase="rotate"),dict(g,op="turnon"),False),4)
        self.assertEqual(label(dict(r,complete=True),g,True),5)


class BlindTests(unittest.TestCase):
    def test_streams(self):
        self.assertTrue(all(not set(ids)&set(HOLDOUT[s]) for s,ids in TRAIN.items()))
        streams = (*STREAMS,DEV,*BLIND)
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
                for a in (ARMS if k==BLIND[0] else ("full",)):
                    self.rows.append(dict(task=f"{self.s}:{i}",init=k,arm=a,instruction=str(i),
                        known=i not in HOLDOUT[self.s],state=str(key),seed=key,settled=str(key),
                        rgb=str(key),steps=220,success=False,stable=False,post=[],events=[],
                        forced=0,trigger=None,probes=[],scores=[],decisions=[],specialized=False,
                        counts=dict(mpc_calls=0,macro_calls=0,mpc_change=0,veto=0,verified=0,
                                    failed_checks=0,budget_checks=0,skill_steps=0)))
            path(self.s,i).write_text(json.dumps(dict(episodes=starts)))
        context = patch("benchmarks.summarize_v38.path_for",path)
        context.start()
        self.addCleanup(context.stop)

    def test_paired(self):
        self.assertEqual(len(validate(self.s,self.rows)),110)
        for replacement in [dict(state="x"),dict(seed=0),dict(steps=500),dict(trigger=99),
                            dict(rgb="x"),dict(success=True),dict(scores=[[.3,True,6,1]])]:
            with self.subTest(replacement=replacement),self.assertRaises(ValueError):
                validate(self.s,[dict(self.rows[0],**replacement),*self.rows[1:]])

    def test_ablation(self):
        row = next(x for x in self.rows if x["arm"]=="no_mpc")
        row["counts"]["macro_calls"]=1
        with self.assertRaises(ValueError):
            validate(self.s,self.rows)
