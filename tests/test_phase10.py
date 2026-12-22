"""Object dynamics, observation fusion, uncertainty response and replay isolation."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

import numpy as np

from rua.active_views import choose_camera, fuse
from rua.episode import replay
from rua.object_replay import ReplayStore, QuantileBuffer
from rua.object_world import Belief, ObjectWorld, features
from rua.table_tracks import TableTracks
from rua.transition_bank import TransitionBank
from rua.visual_pick import experiment, run_scene

ROOT=Path(__file__).resolve().parents[1]/"benchmarks/results"


def scene():
    return [dict(xy=[x,.1],rgb=[i*60,50,80],height=.08,width=.05,bbox=[1,1,16,16],support=200)
            for i,x in enumerate([-.24,-.13,.13,.24])]


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.world=ObjectWorld.load(ROOT/"phase10/calibrated/world.json")
        self.tracks=TableTracks(scene(),0)
        self.b=Belief(self.world,self.tracks)

    def test_calibration_reload(self):
        self.assertEqual(self.world.scales[0],1.)
        self.assertGreater(self.world.scales[4],1.)
        with self.assertRaises(ValueError):
            ObjectWorld(self.world.w,self.world.radii,[1.,1.,1.,1.,float("inf")])

    def test_bounded_calibration(self):
        a,b=QuantileBuffer(3,64),QuantileBuffer(3,64)
        for chunk in np.arange(1000).reshape(10,100):
            a.add(chunk)
        b.add(np.arange(1000))
        self.assertEqual(len(a.values),64)
        self.assertEqual(a.quantile(),b.quantile())
        self.assertLess(a.values.min(),500)
        self.assertGreater(a.values.max(),500)

    def test_storage(self):
        with tempfile.TemporaryDirectory() as d:
            store=ReplayStore(d)
            data=np.zeros((17,4,11))
            for i in range(10):
                store.append(i,data)
            self.assertEqual(sum(len(x) for _,x in store.batches("train",4)),8*17)
            self.assertEqual([k for k,_ in store.shards("calibration")],[8])
            self.assertEqual([k for k,_ in store.shards("test")],[9])
            with self.assertRaises(FileExistsError):
                store.append(1,data)
            data[0,0,0]=np.nan
            with self.assertRaises(ValueError):
                store.append(12,data)

    def test_motion_and_permutation(self):
        state=self.b.state[None].copy()
        state[0,0,3]=.5
        state[0,2,2]+=.12
        pos,radius,mode=self.world.predict(state)
        self.assertEqual(mode.tolist(),[[1,0,2,0]])
        self.assertLess(pos[0,2,2],state[0,2,2])
        self.assertGreater(pos[0,0,0],state[0,0,0])
        np.testing.assert_allclose(self.world.predict(state[:,::-1])[0],pos[:,::-1])
        self.assertGreater(radius[0,0],radius[0,1])
        state[0,0,3]=1.7
        self.assertEqual(features(state)[1][0,0],3)

    def test_risk_envelope(self):
        robot=dict(ee_pos=[-.21,.1,.08],ee_vel=[0.,0.,0.],held_object=False,grip_force=0.)
        paths=np.tile([-.203,.1,.08],(5,1,1))
        self.assertFalse(self.b.evaluate(robot,paths,0.)[1][0])
        self.b.ages[:]=24
        self.assertTrue(self.b.evaluate(robot,paths,0.)[1][0])
        with self.assertRaises(ValueError):
            ObjectWorld(self.world.w,np.full(4,np.nan))

    def test_fusion(self):
        a=scene()
        self.assertIsNone(choose_camera(a,self.tracks,[0.,0.,.3]))
        offset=choose_camera(a[1:],self.tracks,[-.2,0.,.3])
        side=dict(a[0],xy=[-.24-offset,.1])
        combined,count=fuse(a[1:],[side],offset,a)
        self.assertEqual(count,1)
        self.assertEqual(combined[0]["xy"],a[0]["xy"])
        self.assertEqual(fuse(a[1:],[side,side],offset,a)[1],0)
        self.assertEqual(fuse(a[1:],[dict(side,support=30)],offset,a)[1],0)

    def test_model_required(self):
        with self.assertRaises(ValueError):
            experiment(dict(action="run",mode="risk",seed=876,selection=0,clutter=True),None)


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"Optional physics")
class ObjectIntegration(unittest.TestCase):
    def test_active_camera_replay(self):
        w=TransitionBank.load(ROOT/"phase9/next/bank.json").weights()
        model=ObjectWorld.load(ROOT/"phase10/calibrated/world.json")
        r,s=run_scene(876,0,mode="risk",weights=w,clutter=True,world=model,
                      runtime=True,fault="primary_loss")
        self.assertTrue(r["success"] and r["settled"])
        self.assertGreater(r["risk_changes"],0)
        self.assertEqual(np.array(s[-1]["objects"]).shape,(5,4,4))
        ep=json.loads(json.dumps(r["episode"],allow_nan=False))
        frame=next(f for f in ep["events"][-1]["views"] if f["tick"]==7)
        self.assertGreater(frame["recovered"],0)
        self.assertTrue(replay(ep)["visual"]["verified"])
        frame["side"]=[]
        with self.assertRaisesRegex(ValueError,"Side observation"):
            replay(ep)
