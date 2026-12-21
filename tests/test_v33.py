import unittest
import torch

from benchmarks.summarize_v33 import summarize
from jepa_lab.protocol_v33 import TEST, starts
from jepa_lab.train_v33 import targets
from jepa_lab.v33 import (PHASES, Policy, candidates, gate, object_cost, phase_id, recover)


class V33Tests(unittest.TestCase):
    def test_disjoint_rounds(self):
        first,second = [set(starts(i,"libero_goal:0")) for i in (1,2)]
        self.assertFalse(first & second)
        self.assertFalse((first|second)&set(TEST))

    def test_object_target_is_translation_invariant(self):
        b = dict(p=torch.zeros(2,9),pos=torch.zeros(2,3),dst=torch.ones(2,3),
                 endpos=torch.ones(2,3)*.05,travel=torch.zeros(2),endtravel=torch.ones(2)*.05,
                 next_touch=torch.ones(2,2))
        state,dy = targets(b)
        torch.testing.assert_close(dy,torch.ones(2,6))
        for k in ("pos","dst","endpos","p"):
            b[k][:,:3] += 1.
        state2,dy2 = targets(b)
        torch.testing.assert_close(state,state2)
        torch.testing.assert_close(dy,dy2)

    def test_gate_uses_confidence_and_phase(self):
        cost = torch.tensor([[.01,0.]]*3)
        sigma = torch.zeros(2)
        self.assertEqual(gate(cost,sigma,.1,"approach",1.,True)[0],1)
        self.assertEqual(gate(cost,sigma,.1,"pull",1.,True)[0],0)
        self.assertEqual(gate(cost,sigma,.1,"approach",.3,True)[1],"ambiguous")
        self.assertEqual(gate(cost,sigma,.1,"approach",.3,False)[1],"weak_gain")
        self.assertEqual(gate(cost,sigma+.2,.1,"approach",1.,True)[1],"uncertain")
        cost[0,0] = torch.nan
        self.assertEqual(gate(cost,sigma,.1,"pull",1.,True)[1],"nonfinite")

    def test_drawer_debounce_and_ablation(self):
        mem = {"closed":True}
        for _ in range(6):
            self.assertIsNone(recover(mem,[0,0],"pull",True,False))
        self.assertEqual(mem,{"closed":True})
        for _ in range(4):
            self.assertIsNone(recover(mem,[0,0],"pull",True,True))
        self.assertEqual(recover(mem,[0,0],"pull",True,True),"clear")
        self.assertIsNone(recover(mem,[1,0],"pull",True,True))
        self.assertEqual(mem["retry"],0)

    def test_reacquire_lost_grasp_bounded(self):
        mem = {"closed":True}
        recover(mem,[1,1],"carry",False,True)
        actions = [recover(mem,[0,0],"carry",False,True) for _ in range(50)]
        self.assertEqual(actions[:4],[None,"clear","align","close"])
        self.assertEqual(actions.count("clear"),2)
        self.assertIsNone(recover(mem,[0,0],"release",False,True))

    def test_phases_and_controls(self):
        self.assertEqual(PHASES[phase_id("transit")],"carry")
        act = torch.ones(1,4,7)
        obj = torch.zeros(7)
        choices = candidates(act,obj,False)
        self.assertEqual(choices.shape,(24,4,7))
        torch.testing.assert_close(choices[:1],act)
        for phase in PHASES:
            cost = object_cost(torch.zeros(3,24,6),obj,torch.zeros(24,4),choices,
                               torch.zeros(1,4),phase,phase=="pull",True)
            self.assertEqual(cost.shape,(3,24))
            self.assertTrue(torch.isfinite(cost).all())

    def test_no_contact_motion_shrinkage(self):
        net = Policy(contact_scaling=True)
        x = torch.zeros(3,674)
        aux = torch.zeros(3,14)
        for m in net.world:
            for p in m.parameters():
                p.data.zero_()
            m[-1].bias.data[:4] = 1.
        x[0,-1] = 3.
        pred = net.predict(x,aux)
        self.assertTrue((pred[:,0,0]>pred[:,1,0]).all())

    def test_reject_retries_in_disabled_arm(self):
        row = dict(phases={"pull":1},plans=1,reasons={"recover":1},recovery=1,retries=[])
        with self.assertRaises(ValueError):
            summarize([row],"no_recovery")
