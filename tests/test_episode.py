import json
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from rua.config import JEPAConfig
from rua.episode import Episode, metrics, replay
from rua.jepa import ActionConditionedJEPA
from rua.runtime import RUARuntime
from rua.verification import verify
from rua.ws_server import RUAWebServer


class VerificationTests(unittest.TestCase):
    def test_signed_push_geometry(self):
        goal = dict(name="push_object", dir_xy=[1., 0.], _start_obj_pos=[0., 0.], distance_m=.12)
        sample = dict(source="simulation", held=None)
        for x, y, status in [(0, 0, "FAIL"), (-.12, 0, "FAIL"), (.21, 0, "FAIL"),
                             (.12, .08, "FAIL"), (.12, 0, "PASS"), (float("nan"), 0, "UNKNOWN")]:
            with self.subTest(x=x, y=y):
                sample["obj"] = dict(pos=[x, y, 0.], vel=[0., 0., 0.])
                self.assertEqual(verify(goal, sample).status, status)
        sample["obj"] = dict(pos=[.12,0.,0.], vel=[0.,0.,0.], visible=False)
        self.assertEqual(verify(goal, sample).status, "UNKNOWN")
        sample["obj"]["visible"] = True
        sample["source"] = "franka_feedback"
        self.assertEqual(verify(goal, sample).status, "UNKNOWN")

    def test_metric_denominators(self):
        cases = [dict(status="PASS", audit="FAIL", post=["FAIL"]*10),
                 dict(status="PASS", audit="PASS", post=["PASS"]*9+["FAIL"]),
                 dict(status="PASS", audit="UNKNOWN", post=[])]
        self.assertEqual(metrics(cases)["false_success_rate"], .5)
        self.assertEqual(metrics(cases)["sustained_success_rate"], 0)
        self.assertIsNone(metrics([])["sustained_success_rate"])
        self.assertIsNone(metrics([])["false_success_rate"])

    def test_no_physical_or_truncated_replay(self):
        log = Episode(capacity=1)
        with self.assertRaises(ValueError):
            replay({**log.export(), "simulation": False})
        log.record("revision")
        log.record("revision")
        with self.assertRaises(ValueError):
            replay(log.export())

    def test_visual_shadow_cannot_change_cem(self):
        obs = RUARuntime()._arm_observation()
        a = ActionConditionedJEPA(JEPAConfig())
        b = ActionConditionedJEPA(JEPAConfig(shadow_mode=True))
        b.world_hint = object()
        base = a.plan_action(obs, [.2, .1, .24], 1.)
        def substitute(hint, samples, costs, *args):
            return -costs, dict(applied=True, changed=True)
        with patch("rua.jepa.rerank", side_effect=substitute):
            trial = b.plan_action(obs, [.2, .1, .24], 1.)
        np.testing.assert_array_equal(base.action, trial.action)
        self.assertTrue(b.metrics.visual_mpc["would_change"])
        self.assertFalse(b.metrics.visual_mpc["applied"])


class EpisodeTests(unittest.IsolatedAsyncioTestCase):
    async def test_failure_and_success_replay_via_api(self):
        rt = RUARuntime()
        rt.cfg.jepa.shadow_mode = True
        rt.agent.llm.plan_with_remote = AsyncMock(return_value=None)
        await rt.agent.plan_and_dispatch("把红色马克杯往右推12厘米")
        rt.step_once()
        rt.agent.suspend_active("test")
        rt.step_once()
        rt.agent.resume_suspended()
        rt.inject_disturbance("move_object", dict(obj_id="blue_cube", x=-.06, y=.16))
        await rt.agent.plan_and_dispatch("把蓝块往右推12厘米")
        for _ in range(125):
            rt.step_once()
        api = RUAWebServer(rt)
        api._send_http = AsyncMock()
        await api._handle_api(None, "GET", "/v1/episode", b"")
        data = json.loads(api._send_http.await_args.args[3])
        self.assertEqual(data["ticks"], data["shadow_count"])
        self.assertIn("latent_rmse", data["shadow"])
        first = replay(data)
        self.assertEqual(first, replay(data))
        self.assertEqual(first["metrics"]["terminal"], 2)
        self.assertEqual(first["metrics"]["false_success_rate"], 0.)
        self.assertEqual(first["metrics"]["sustained_success_rate"], .5)
        self.assertEqual(first["results"][0]["detail"], "PUSH_APPROACH_BLOCKED")
        data["events"][-1]["state"]["grip"] = -100
        with self.assertRaisesRegex(ValueError, "divergence"):
            replay(data)
