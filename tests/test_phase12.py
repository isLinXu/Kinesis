"""Five-step contact forecasts, curriculum isolation, and stack task audit."""
from copy import deepcopy
import importlib.util
import json
import unittest

import numpy as np

from benchmarks.course_phase12 import DATA, compile_course, gate
from benchmarks.run_phase11 import models
from rua.contact_horizon import LiftHorizon
from rua.episode import replay
from rua.stack_task import survey, run_stack
from rua.visual_pick import experiment


class LiftTests(unittest.TestCase):
    def setUp(self):
        self.model=LiftHorizon.load(DATA/"fit/lift.json")

    def test_causal_predictions(self):
        robot=dict(pads=[[8.,2.],[7.,2.]],gripper=.62,ee_vel=[0.,0.,0.])
        cmd=np.zeros((5,2,3))
        cmd[:,:,2]=.014
        cmd[-1,1,2]=.004
        z,f,risk=self.model.predict(robot,cmd)
        self.assertEqual(z.shape,(5,2))
        self.assertTrue(np.all((f>=0)&(f<=60)))
        np.testing.assert_allclose(f[:4,0],f[:4,1])
        self.assertNotEqual(z[4,0],z[4,1])
        self.assertEqual(risk[0],risk[1])
        self.assertTrue(np.all((risk>=0)&(risk<=1)))
        self.assertIn(self.model.choose(robot)["limit"],(.007,.014))

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            LiftHorizon(self.model.coeff,self.model.risk,dict(limit=.014,replans=2))
        with self.assertRaises(ValueError):
            LiftHorizon(np.full((5,19,2),np.nan),self.model.risk,self.model.skill)
        with self.assertRaises(ValueError):
            experiment(dict(seed=1,stack=True,action="preview"),None)

    def test_survey_deduplicates(self):
        a=dict(xy=[.2,.1],rgb=[255,0,0])
        b=dict(xy=[-.2,.1],rgb=[0,255,0])
        result=survey(lambda x:[a] if x<=0 else [b,a],2)
        self.assertEqual(result["objects"],[b,a])
        self.assertIn("right",result)

    def test_course_isolation(self):
        rows=json.loads((DATA/"paired.json").read_text())
        course=compile_course(rows,620000)
        self.assertTrue(all(x["seed"]>=620000 for x in course["lessons"]))
        self.assertEqual(len(course["evidence"]),6)
        for start in (610000,510000):
            with self.assertRaises(ValueError):
                compile_course(rows,start)
        with self.assertRaises(ValueError):
            compile_course(rows*2,620000)
        with self.assertRaises(ValueError):
            gate(course,[])

    def test_gate_rejects_false_success(self):
        course=dict(lessons=[dict(seed=1,selection=0,fault=None)])
        r=dict(seed=1,selection=0,fault=None,motion_authorized=False,success=True,settled=True,steps=4)
        self.assertEqual(gate(course,[dict(r,arm="frozen"),dict(r,arm="candidate",settled=False)]),"reject")


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"Optional physics")
class TaskTests(unittest.TestCase):
    def test_resume_and_replay(self):
        params=models()
        params["contact"]=LiftHorizon.load(DATA/"fit/lift.json")
        r=run_stack(610000,0,**params,runtime=True,fault="drop")
        self.assertTrue(r["success"] and r["settled"])
        self.assertEqual([p["task"] for p in r["plan"]],["uncover","retrieve","resume_retrieval","verified"])
        self.assertFalse(r["motion_authorized"])
        ep=json.loads(json.dumps(r["episode"],allow_nan=False))
        self.assertTrue(replay(ep)["visual"]["verified"])
        for e in ep["events"]:
            if e.get("phase")=="lift":
                self.assertEqual(len(e["world"]["prediction"]["interaction"]["forces"]),5)
        bad=deepcopy(ep)
        bad["events"][-1]["views"][0]["objects"][0]["xy"][0]+=.01
        with self.assertRaisesRegex(ValueError,"camera divergence"):
            replay(bad)
        ep["events"][-1]["plan"].pop(2)
        with self.assertRaisesRegex(ValueError,"plan divergence"):
            replay(ep)

    def test_no_blind_resume(self):
        params=models()
        params["contact"]=LiftHorizon.load(DATA/"fit/lift.json")
        r=run_stack(610000,1,**params,fault="blind")
        self.assertEqual(r["reason"],"incomplete_view")
        self.assertFalse(r["success"])
