"""Simulation-only reranking invariants without a GPU or model download."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from rua.config import JEPAConfig
from rua.embodiment import SimTabletopAdapter
from rua.jepa import ActionConditionedJEPA
from rua.world_mpc import WorldHint, rerank


class WorldMPCTests(unittest.TestCase):
    def setUp(self):
        self.hint = WorldHint(1., (0, 0, 0), np.tile(np.eye(3), (4, 1)), np.eye(3), "test", .04)
        self.samples = np.zeros((3, 4, 4))
        self.samples[0, :, 1] = .01
        self.samples[1:, :, 0] = .01
        self.cost = np.array([1., 1.01, 1.1])

    def rank(self, hint=None, weight=1, collision=None, boundary=None):
        with patch("rua.world_mpc.time.monotonic", return_value=1.02):
            return rerank(hint or self.hint, self.samples, self.cost,
                          np.zeros(3) if collision is None else collision,
                          np.zeros(3) if boundary is None else boundary,
                          np.zeros(3), np.array([.1, 0, 0]), .04, weight, 3)

    def test_bounded_near_tie(self):
        costs, info = self.rank()
        self.assertEqual(costs.argmin(), 1)
        self.assertTrue(info["changed"])
        self.assertEqual(costs[2], self.cost[2])
        self.assertLessEqual(info["base_cost_delta"], .03)

    def test_cannot_replace_progress_with_retreat(self):
        self.samples[0, 0, :] = [.01, 0, 0, 0]
        self.samples[1, 0, 0] = -.005
        costs, status = self.rank()
        self.assertEqual(status["veto"], "retreat")
        self.assertIs(costs, self.cost)

    def test_never_prefer_collision_or_boundary(self):
        for key in ("collision", "boundary"):
            costs, info = self.rank(**{key: np.array([0, .0001, 0])})
            self.assertFalse(info["applied"])
            np.testing.assert_array_equal(costs, self.cost)

    def test_invalid_stale_drift_and_disabled(self):
        for change in (dict(at=.5), dict(at=2.), dict(dt=.05), dict(origin=(.1, 0, 0)),
                       dict(goal_basis=np.zeros((3, 3))), dict(action_basis=np.full((12,3), np.nan))):
            self.assertFalse(self.rank(replace(self.hint, **change))[1]["applied"])
        np.testing.assert_array_equal(self.rank(weight=0)[0], self.cost)

    def test_physical_state_keeps_original_cem(self):
        obs = SimTabletopAdapter().get_observation()
        obs["robot"]["state_source"] = "franka_feedback"
        planner = ActionConditionedJEPA(JEPAConfig(visual_mpc_weight=1))
        planner.world_hint = replace(self.hint, origin=tuple(obs["robot"]["ee_pos"]))
        with patch("rua.jepa.rerank", side_effect=AssertionError("unexpected hardware rerank")):
            plan = planner.plan_action(obs, [.1, 0, .3], 1.)
        self.assertFalse(planner.metrics.visual_mpc["applied"])
        self.assertTrue(np.isfinite(plan.action).all())
