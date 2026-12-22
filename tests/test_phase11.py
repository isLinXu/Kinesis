"""Simulation-only paired intervention learning, replay and six-object recovery."""
import importlib.util
import json
import unittest

import numpy as np

from benchmarks.run_phase11 import models
from rua.contact_world import ContactModel, dataset
from rua.episode import replay
from rua.visual_pick import experiment, recommend, run_scene


class ContactTests(unittest.TestCase):
    def setUp(self):
        self.model=models()["contact"]

    def test_failure_evidence(self):
        row=next(x for x in self.model.records if x["failed"]==[True,False])
        self.assertIsNone(self.model.alternative(dict(limit=.014,neighbors=[])))
        self.assertIsNone(self.model.alternative(dict(limit=.007,neighbors=[row["seed"]])))
        retry=self.model.alternative(dict(limit=.014,neighbors=[row["seed"]]))
        self.assertEqual(retry,dict(limit=.007,witnesses=[row["seed"]]))

    def test_bounded_contact_predictions(self):
        robot=dict(pads=[[8.,2.5],[7.,3.]],ee_vel=[0.,0.,0.],gripper=.65)
        decision=self.model.choose(robot)
        self.assertIn(decision["limit"],(.014,.007))
        self.assertTrue(0<=decision["normal"]<=1 and 0<=decision["gentle"]<=1)
        z,f=self.model.forecast(robot,np.array([[0,0,.014],[0,0,.007]]))
        self.assertTrue(np.all(abs(z)<=.005) and np.all((0<=f)&(f<=60)))
        self.assertNotEqual(z[0],z[1])
        self.assertNotEqual(f[0],f[1])

    def test_reject_corrupt_or_unpaired(self):
        with self.assertRaises(ValueError):
            ContactModel(self.model.coeff,self.model.records*2)
        with self.assertRaises(ValueError):
            ContactModel(np.full((17,2),np.nan),self.model.records)
        with self.assertRaises(ValueError):
            dataset([(dict(seed=1),dict(seed=2))])
        with self.assertRaises(ValueError):
            experiment(dict(action="run",seed=1,mode="contact",selection=0),None)

    def test_visible_clearance(self):
        rows=[dict(xy=[.01*i,.1],width=.05) for i in range(6)]
        self.assertIsNone(recommend(rows))
        rows[-1]["xy"]=[.24,.13]
        self.assertEqual(recommend(rows),5)
        self.assertIsNone(recommend(rows[1:]))


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"Optional physics")
class ContactIntegration(unittest.TestCase):
    def test_reobserved_retry_and_pad_audit(self):
        r,_=run_scene(530000,0,mode="contact",fault="early_open",dense=True,runtime=True,**models())
        self.assertTrue(r["success"] and r["settled"])
        self.assertFalse(r["motion_authorized"])
        self.assertNotEqual(r["retry"]["limit"],r["lift_choice"]["limit"])
        self.assertTrue(r["retry"]["witnesses"])
        self.assertEqual(sum(p["stage"]=="reopen" for p in r["stages"]),1)
        data=json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertEqual(data["physics_version"],6)
        self.assertEqual(len(data["events"][0]["world"]["prediction"]["objects"][0]),6)
        self.assertTrue(replay(data)["visual"]["verified"])
        data["events"][0]["pads"][0][0]+=2
        with self.assertRaisesRegex(ValueError,"Pad measurement"):
            replay(data)

    def test_unseen_target(self):
        r,s=run_scene(530000,2,mode="contact",fault="hide",dense=True,**models())
        self.assertEqual(r["reason"],"missing_instance")
        self.assertFalse(s)
