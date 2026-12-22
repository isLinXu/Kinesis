"""Cross-module contracts for the second Kinesis milestone."""
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from rua.agent import SkillTask
from rua.episode import replay
from rua.runtime import RUARuntime
from rua.skills import Skill, default_engine
from rua.verification import Verdict
from rua.world import WorldState
from rua.ws_server import RUAWebServer


ROOT = Path(__file__).resolve().parents[1]
MOVE = dict(tick=35, obj_id="blue_cube", x=.16, y=.04)


def demo():
    return json.loads((ROOT / "web/inspector-example.json").read_bytes())


class WorldTests(unittest.TestCase):
    def test_isolation_and_sequence(self):
        r = RUARuntime()
        returned = r.step_once()
        returned["robot"]["ee_pos"][0] = 50
        self.assertNotEqual(r.world.observation["robot"]["ee_pos"][0], 50)
        replay(r.episode.export())
        w = r.world_snapshot()
        self.assertEqual((w.prediction["from_seq"], w.prediction["to_seq"]), (0, w.sequence))
        self.assertEqual(w.trace()["sequence"], 1)
        w.prediction["ee"][0] = 50
        w.export()["devices"]["desktop_robot"]["pos"][0] = 20
        self.assertNotEqual(r.world.prediction["ee"][0], 50)
        self.assertNotEqual(w.devices["desktop_robot"]["pos"][0], 20)
        r.inject_disturbance("move_object", MOVE)
        self.assertFalse(r.world_snapshot().prediction)
        self.assertNotEqual(w.observation["objects"]["blue_cube"]["pos"][0], MOVE["x"])
        r.reset_all()
        self.assertNotEqual(w.episode_id, r.world.episode_id)
        self.assertFalse(r.world.prediction)
        r.step_once()
        self.assertEqual(r.world.sequence, 2)

    def test_mixed_sources_and_future_pair(self):
        r = RUARuntime()
        obs = r._arm_observation()
        obs["robot"]["state_source"] = "franka_feedback"
        for seq, source, fresh in [(3, "simulation", False), (5, "franka_feedback", False),
                                   (4, "franka_feedback", True)]:
            vision = dict(last_pair=dict(seq=seq, source=source), fresh=True)
            with patch.object(r.models.vision_sync, "snapshot", return_value=vision):
                world = WorldState.capture(r, 4, obs)
            self.assertEqual(world.sources["arm"], "franka_feedback")
            self.assertEqual(world.sources["objects"], "simulation")
            self.assertEqual(world.vision["fresh"], fresh)
            self.assertTrue(vision["fresh"])

    def test_stop_and_hidden_obstacle(self):
        r = RUARuntime()
        r.desktop_robot.visible = False
        r.env.emergency_stop()
        r.step_once()
        self.assertNotIn("safety_radius", r.world.trace()["devices"]["desktop_robot"])
        self.assertFalse(r.world.prediction)


class SkillTests(unittest.TestCase):
    def test_registry_scope(self):
        engine = default_engine()
        self.assertEqual((len(engine.arm), len(engine.immediate)), (14, 6))
        engine.register("local", Skill(lambda *args: "done"))
        self.assertNotIn("local", default_engine().catalog())
        with self.assertRaises(ValueError):
            engine.register("local", lambda *args: None)
        for skill in (Skill(None), Skill(print, stable_ticks=0), Skill(print, command=1)):
            with self.assertRaises(ValueError):
                engine.register("bad", skill)

    def test_closed_on_invalid_status_and_verdict(self):
        engine = default_engine()
        task = SkillTask("local")
        self.assertEqual(engine.advance(None, task, {}, .04), "failed")
        self.assertEqual(task.failure_reason, "UNREGISTERED_SKILL")
        engine.register("local", Skill(lambda *a: "ok", predicate=lambda *a: Verdict("OK", "")))
        self.assertEqual(engine.advance(None, task, {}, .04), "failed")
        self.assertEqual(task.failure_reason, "INVALID_SKILL_STATUS")
        obs = RUARuntime().world.observation
        for i in range(10):
            _, _, verdict, waiting = engine.assess(task, obs)
            self.assertEqual(verdict.status, "UNKNOWN")
            self.assertEqual(waiting, i < 9)

    def test_consecutive_samples_and_identity(self):
        engine = default_engine()
        seq = iter(("PASS", "FAIL", "PASS", "PASS"))
        engine.register("local", Skill(lambda *a: "done", 2, predicate=lambda *a: Verdict(next(seq), "")))
        t = SkillTask("local")
        obs = RUARuntime().world.observation
        self.assertEqual([engine.assess(t, obs)[3] for _ in range(4)], [True, False, True, False])
        self.assertNotEqual(t.skill_id, SkillTask("local").skill_id)


class InspectorTests(unittest.IsolatedAsyncioTestCase):
    def test_old_files(self):
        folder = ROOT / "benchmarks/results/phase1"
        for name, stable in (("blue_cube_25hz_12cm", 1), ("red_mug_25hz_12cm_blocked", 0)):
            self.assertEqual(replay(json.loads((folder / (name+".json")).read_bytes()))["metrics"]["stable"], stable)

    def test_mixed_device_trace(self):
        d = demo()
        d["events"][-1]["world"]["sources"]["desktop_robot"] = "device_adapter"
        with self.assertRaises(ValueError):
            replay(d)

    def test_invalid_branch(self):
        d = demo()
        for params in [dict(tick=-1), dict(tick=d["ticks"]), dict(tick=True), dict(obj_id="unknown"),
                       dict(x=.48), dict(y=float("nan"))]:
            with self.assertRaises(ValueError):
                replay(d, perturbation={**MOVE, **params})

    def test_baseline_must_match_even_after_injection(self):
        for field, value in [("source", "franka_feedback"), ("dt", 0), ("dt", float("inf")), ("state", {})]:
            d = demo()
            d["events"][-1][field] = value
            with self.assertRaises(ValueError):
                replay(d, perturbation=MOVE)

    async def test_readonly_api(self):
        r = RUARuntime()
        r.step_once()
        api = RUAWebServer(r)
        api._send_http = AsyncMock()

        async def request(path, payload=None, expected=200):
            await api._handle_api(None, "GET" if payload is None else "POST", "/v1/"+path,
                                  json.dumps(payload).encode() if payload else b"")
            _, code, _, body = api._send_http.await_args.args[:4]
            self.assertEqual(code, expected)
            return json.loads(body)

        self.assertEqual((await request("world"))["sequence"], r.world.sequence)
        self.assertTrue((await request("skills"))["execution"]["push_object"]["recovery"])
        d = demo()
        steps = {e["tick"]: e for e in d["events"] if e["kind"] == "step"}
        for e in d["events"]:
            if e.get("final"):
                self.assertEqual(steps[e["tick"]]["skill_id"], e["goal"]["skill_id"])
        before = json.dumps(r.episode.export())
        payload = dict(episode=d, disturbance=MOVE)
        with patch.object(r.hardware, "dispatch_step") as dispatch:
            report = await request("episode/replay", payload)
            self.assertEqual(report["metrics"]["stable"], 1)
            branch = report["branch"]
            self.assertEqual(branch["metrics"]["stable"], 0)
            self.assertEqual(branch["positions"][34], steps[34]["state"]["objects"]["blue_cube"])
            self.assertEqual(branch["positions"][35][:2], [.16, .04])
            async with api._inspector_lock:
                await request("episode/replay", payload, 409)
            d["dropped"] = 1
            await request("episode/replay", payload, 400)
            dispatch.assert_not_called()
        self.assertEqual(before, json.dumps(r.episode.export()))
        self.assertEqual(r.world.observation, r._arm_observation())
