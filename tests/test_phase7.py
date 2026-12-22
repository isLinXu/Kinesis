"""Panda runtime integration, open-set tracking and replay-gated contact calibration."""
import asyncio
import importlib.util
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

from rua.config import RUAConfig
from rua.episode import replay
from rua.instances import detect, InstanceTracker, associate
from rua.runtime import RUARuntime
from rua.tactile import LiftBank, compare


class Vision(unittest.TestCase):
    def setUp(self):
        self.bgr=np.full((128,160,3),100,np.uint8)
        self.z=np.ones((128,160))
        self.k=np.array([[230.,0,80],[0,230.,64],[0,0,1.]])
        self.z[20:40,20:55]=.96
        self.z[90:110,110:130]=.93
        self.bgr[90:110,110:130]=[212,45,184]

    def test_neutral_and_unseen(self):
        frame=detect(self.bgr,self.z,self.k,0)
        self.assertEqual([r["height_m"] for r in frame["instances"]],[.04,.07])
        self.assertTrue(all(r["label"]=="unknown" for r in frame["instances"]))
        self.assertIsNotNone(frame["instances"][0]["axis"])
        self.assertIsNone(frame["instances"][1]["axis"])

    def test_vocabulary_alignment(self):
        frame=detect(self.bgr,self.z,self.k,0)
        hit=dict(label="novel",score=.85,box_norm=[20/160,20/128,55/160,40/128])
        associate(frame,[hit,dict(hit,label="other")])
        self.assertEqual(frame["instances"][0]["label"],"unknown")
        associate(frame,[hit])
        self.assertEqual(frame["instances"][0]["label"],"novel")
        self.assertEqual(frame["instances"][1]["label"],"unknown")

    def test_dropout(self):
        self.assertEqual(detect(self.bgr,self.z,self.k,.2)["status"],"stale")
        self.assertEqual(detect(self.bgr,self.z*0,self.k,0)["status"],"no_depth")
        rng=np.random.default_rng(13)
        self.assertEqual(detect(self.bgr,rng.uniform(.3,1.5,self.z.shape),self.k,0)["status"],"no_support")

    def test_occlusion_and_ambiguity(self):
        t=InstanceTracker()
        f=detect(self.bgr,self.z,self.k,0)
        a=t.update(f,0)["instances"][0]["track"]
        self.assertEqual(t.update(dict(instances=[]),.1)["instances"],[])
        self.assertEqual(t.update(f,.2)["instances"][0]["track"],a)
        self.assertEqual(t.update(f,.2)["status"],"out_of_order")
        dup=dict(instances=[f["instances"][0]]*2)
        self.assertTrue(all(r["surface_xyz"] is None for r in t.update(dup,.3)["instances"]))
        self.assertNotEqual(t.update(f,1)["instances"][0]["track"],a)


class Learning(unittest.TestCase):
    def test_memory(self):
        rows=[dict(id=str(i),stable=True,failures=[],loads={"blue_cube":20.}) for i in range(2)]
        self.assertFalse(LiftBank(rows[:1]).thresholds())
        bank=LiftBank(rows)
        self.assertEqual(bank.thresholds(),dict(blue_cube=14.))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"lift.json"
            bank.save(path)
            self.assertEqual(LiftBank.load(path).thresholds(),bank.thresholds())
            with self.assertRaises(FileExistsError):
                bank.save(path)
        with self.assertRaises(ValueError):
            LiftBank(rows*2)
        with self.assertRaises(ValueError):
            bank.ingest(dict(episode_id="other",physics_version=2))

    def test_regression_gate(self):
        a=[dict(scene=i,stable=True,recoveries=0,ticks=120,peak_n=12.,false_successes=0) for i in range(2)]
        b=[dict(r,ticks=112) for r in a]
        self.assertEqual(compare(a,a),"retain")
        self.assertEqual(compare(a,b),"candidate")
        b[0]["peak_n"]=19.
        self.assertEqual(compare(a,b),"reject")
        with self.assertRaises(ValueError):
            compare(a,b[::-1])


@unittest.skipUnless(importlib.util.find_spec("mujoco") and importlib.util.find_spec("scipy"),"Optional physics")
class Runtime(unittest.TestCase):
    def setUp(self):
        self.rt=RUARuntime(RUAConfig(),physics="mujoco")

    def test_contact_task_and_exact_replay(self):
        r=self.rt
        r.mission.start(r,dict(goals=[dict(obj_id="blue_cube",zone_id="tray_a")]))
        for _ in range(320):
            r.step_once()
            if r.mission.status!="running":
                break
        self.assertEqual(r.mission.status,"succeeded")
        data=json.loads(json.dumps(r.episode.export(),allow_nan=False))
        self.assertEqual(data["physics_version"],3)
        bank=LiftBank()
        self.assertTrue(bank.ingest(data)["missions"][0]["stable"])
        self.assertGreater(bank.rows[data["episode_id"]]["loads"]["blue_cube"],1)
        with self.assertRaises(ValueError):
            bank.ingest(data)
        step=next(e for e in data["events"] if e["kind"]=="step" and e["state"]["held"])
        step["scene"]["contacts"].clear()
        with self.assertRaisesRegex(ValueError,"scene divergence"):
            replay(data)

    def test_reset_and_stop(self):
        r=self.rt
        p=r.env
        self.assertEqual(p.model.nu,8)
        self.assertEqual(len(p.joint_angles),7)
        self.assertFalse(asyncio.run(r.connect_arm("franka",{}))["ok"])
        for _ in range(6):
            r.step_once(1/60)
        self.assertAlmostEqual(p.sim_time,.1)
        np.testing.assert_allclose(p.ee_pos,p.kin.forward_kinematics(p.kin.q)["tcp_pos"],atol=1e-6)
        p.emergency_stop()
        q=p.data.qpos.copy()
        r.step_once()
        np.testing.assert_array_equal(p.data.qpos,q)
        r.reset_all()
        self.assertEqual(p.sim_time,0.)
        self.assertEqual(r.episode.summary()["physics_version"],3)

    def test_browser_json_zero(self):
        r=self.rt
        r.step_once()
        episode=r.episode.export()
        row=next(e for e in episode["events"] if e["kind"]=="step")
        row["command"].update(dx=0,dy=0,dz=0)
        self.assertEqual(replay(episode)["ticks"],1)

    def test_scan_read_only(self):
        r=self.rt
        q=r.env.data.qpos.copy()
        frame=asyncio.run(r.scan_instances())
        self.assertGreaterEqual(len(frame["instances"]),3)
        self.assertFalse(frame["motion_authorized"])
        np.testing.assert_array_equal(q,r.env.data.qpos)
        self.assertEqual(r.world_snapshot().sources["physics"],"mujoco")
        self.assertEqual(r.episode.tick,0)
        previous=r.last_scan
        snap=asyncio.run(r.scan_instances("cup. block."))
        self.assertTrue(snap["snapshot_only"])
        self.assertEqual(snap["grounding"],"unavailable")
        self.assertIs(r.last_scan,previous)
        r.reset_vision_sync()
        r.step_once()
        tracked=asyncio.run(r.scan_instances())
        self.assertEqual(tracked["instances"][0]["state"],"tracked")
        r.reset_all()
        self.assertNotIn("instances",r.world_snapshot().vision)
