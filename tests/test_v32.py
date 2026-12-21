import unittest
from types import SimpleNamespace

import torch

from benchmarks.collect_v32 import tactile
from jepa_lab.protocol_v32 import TEST, COLLECT
from jepa_lab.v32 import (choose, contact_prior, Controller, decode, KINDS, pool,
                           recovery_state, rotation, uncertainty)


class V32Tests(unittest.TestCase):
    def test_disjoint_indices(self):
        self.assertFalse(set(TEST) & (set(COLLECT) | set(range(16))))
        self.assertEqual(len(set(TEST)),3)

    def test_touch_has_no_target_or_self_contact(self):
        sides = [("gripper0_leftfinger","left"), ("gripper0_finger_joint2_tip","right"),
                 ("robot0_link",""), ("unrelated_object","")]
        data = SimpleNamespace(ncon=2, contact=[SimpleNamespace(geom1=0,geom2=2),
                                                SimpleNamespace(geom1=3,geom2=1)])
        env = SimpleNamespace(sim=SimpleNamespace(data=data))
        self.assertEqual(tactile(env,sides),[0,1])
        data.contact[0].geom2 = 3
        self.assertEqual(tactile(env,sides),[1,1])

    def test_contact_prior_and_ensemble_shapes(self):
        net = Controller()
        prior = torch.zeros(5,4)
        touch = torch.tensor([[0.,1.]]).expand(5,-1)
        out = decode(contact_prior(torch.zeros(5,9),touch), prior)
        self.assertTrue((out[:,7]<.1).all())
        self.assertTrue((out[:,8]>.9).all())
        preds = torch.stack([m(torch.zeros(5,674)) for m in net.world])
        self.assertEqual(uncertainty(preds).shape,(5,))
        self.assertTrue((uncertainty(preds[:1].expand_as(preds))==0).all())

    def test_recovery_debounce_and_reset(self):
        mem = {"closed":True}
        self.assertFalse(recovery_state(mem,[1,1],False))
        self.assertFalse(recovery_state(mem,[0,0],False))
        self.assertTrue(recovery_state(mem,[0,0],False))
        self.assertFalse(recovery_state(mem,[1,1],False))
        for _ in range(6):
            self.assertFalse(recovery_state(mem,[0,0],True))
        self.assertFalse(mem["held"])

    def test_quaternion_antipodes_and_relative_yaw(self):
        p = torch.zeros(1,9)
        p[0,6] = 1.
        q = p.clone()
        q[0,5:7] = torch.tensor([.6,.8])
        torch.testing.assert_close(rotation(p,q),torch.tensor([[0.,0.,4.8]]))
        torch.testing.assert_close(rotation(p,q),rotation(p,-q))

    def test_pool_keeps_actor_and_binary_grip(self):
        a = torch.ones(1,4,7)
        a[:,:,3:6] = 0.
        actions = pool(a)
        self.assertEqual(actions.shape,(len(KINDS),4,7))
        torch.testing.assert_close(actions[:1],a)
        self.assertTrue((actions.abs()<=1).all())
        self.assertTrue((actions[:,:,6].abs()==1).all())
        self.assertGreater(actions[:, :, 3:6].abs().max(),0)
        self.assertTrue((actions[:,0,6]!=actions[:,-1,6]).any())

    def test_gate_vetoes_disagreement_uncertainty_and_nonfinite(self):
        costs = torch.tensor([[1.,.1],[1.,.2],[1.,.3]])
        sigma = torch.tensor([.01,.01])
        self.assertEqual(choose(costs,sigma,.1,True),(1,"intervene"))
        self.assertEqual(choose(costs,sigma,.001,True),(0,"uncertain"))
        self.assertEqual(choose(costs,sigma,.001,False),(1,"intervene"))
        costs[0,1] = 1.1
        self.assertEqual(choose(costs,sigma,.1,True),(0,"weak_gain"))
        costs[0,1] = float("nan")
        self.assertEqual(choose(costs,sigma,.1,False),(0,"nonfinite"))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        from benchmarks.summarize_v32 import TASKS, ARMS
        self.reports = {}
        for arm in ARMS:
            episodes = [
                dict(task=t, init=i, state=f"{t}.{i}", seed=4100+i, steps=4,
                     termination="success", stage="success", success=True, plans=1,
                     choices={"policy":1}, reasons={"direct":1}, instruction=t,
                     mean_uncertainty=.03)
                for t in TASKS for i in TEST
            ]
            self.reports[arm] = dict(arm=arm, base="same", device="cpu", mujoco="3",
                                     model=None if arm=="v31" else "adapter", episodes=episodes)

    def test_reject_duplicate_or_missing_arm(self):
        from benchmarks.summarize_v32 import validate
        self.assertEqual(len(validate(self.reports,[])["gated"]),24)
        rows = self.reports["mpc"]["episodes"]
        rows[0] = rows[1]
        with self.assertRaises(ValueError):
            validate(self.reports,[])

    def test_reject_state_overlap_or_mismatch(self):
        from benchmarks.summarize_v32 import validate
        row = self.reports["gated"]["episodes"][0]
        with self.assertRaises(ValueError):
            validate(self.reports,[row])
        row["state"] = "altered"
        with self.assertRaises(ValueError):
            validate(self.reports,[])

    def test_reject_mislabeled_intervention(self):
        from benchmarks.summarize_v32 import validate
        self.reports["actor"]["episodes"][0].update(choices={"rotate":1},reasons={"intervene":1})
        with self.assertRaises(ValueError):
            validate(self.reports,[])
