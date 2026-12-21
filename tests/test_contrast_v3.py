import unittest

import torch

from jepa_lab.contrast_v3 import alternative_indices, displacement_nce, spread_loss


class ContrastTest(unittest.TestCase):
    def test_negative_requires_distinct_same_domain_sequence(self):
        ids = torch.tensor([1, 1, 1, 2, 2, 3])
        a = torch.tensor([0., .01, 1., 0., 0., 1.])[:, None, None].expand(-1, 16, 7)
        idx, ok = alternative_indices(ids, a)
        self.assertEqual(ok.tolist(), [True, True, True, False, False, False])
        self.assertEqual(idx[:2].tolist(), [2, 2])
        self.assertIn(idx[2].item(), (0, 1))

    def test_contrast_rewards_matching_displacement_and_detaches_teacher(self):
        z = torch.ones(2, 2)
        teacher = torch.tensor([[2., 1.], [1., 1.]], requires_grad=True)
        pos = torch.tensor([[2., 1.5], [1., 1.]], requires_grad=True)
        neg = torch.tensor([[1., 2.], [1., 1.]])
        ok = torch.ones(2, dtype=torch.bool)
        loss = displacement_nce(z, z, teacher, pos, neg, ok)
        self.assertLess(loss, displacement_nce(z, z, teacher, neg, pos, ok))
        self.assertEqual(displacement_nce(z, z, teacher, pos, neg, ~ok), 0.)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(pos.grad).all())
        self.assertGreater(pos.grad[0].norm(), 0.)
        self.assertEqual(pos.grad[1].norm(), 0.)

    def test_domain_offsets_cannot_hide_collapse(self):
        ids = torch.arange(2).repeat_interleave(4)
        collapsed = (10. * ids[:, None]).expand(-1, 4).requires_grad_()
        full = 2. * torch.eye(4).repeat(2, 1)
        rank_one = torch.tensor([1., -1., 1., -1.]).repeat(2)[:, None].expand(-1, 4)
        loss = spread_loss(collapsed, ids)
        self.assertGreater(loss, spread_loss(full, ids))
        self.assertGreater(spread_loss(rank_one, ids), spread_loss(full, ids))
        torch.testing.assert_close(spread_loss(full + collapsed, ids), spread_loss(full, ids))
        loss.backward()
        self.assertTrue(torch.isfinite(collapsed.grad).all())
        self.assertEqual(spread_loss(full[:2], ids[:2]), 0.)
