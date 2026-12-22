"""Contracts for CAD traces, bounded disturbance forks and recovery."""
import json
from pathlib import Path
import unittest
from unittest.mock import AsyncMock, patch

from rua.config import RUAConfig
from rua.counterfactual import compare
from rua.episode import replay
from rua.embodiment import ActionCommand, SimTabletopAdapter
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


MOVE = dict(tick=35, obj_id="blue_cube", x=.16, y=.04)


def example():
    return json.loads((Path(__file__).resolve().parents[1] / "web/inspector-example.json").read_bytes())


def start(name="push_object"):
    rt = RUARuntime(RUAConfig())
    assert rt.agent.execute_skill_program([dict(name=name, args=dict(obj_id="blue_cube"))])["ok"]
    return rt


class SceneTests(unittest.TestCase):
    def test_joints_and_obstacle_follow_step(self):
        rt = start()
        rt.inject_disturbance("spawn_obstacle", dict(x=.28, y=-.15, oscillate=True))
        for _ in range(3):
            obs = rt.step_once()
            scene = rt.episode.events[-1]["scene"]
            self.assertEqual(len(scene["q"]), 7)
            self.assertEqual(scene["q"], obs["robot"]["joint_angles"])
            self.assertEqual(scene["obstacle"], obs["obstacle"])
            self.assertEqual(scene["slide"], obs["robot"]["finger_slide"])
        trace = rt.episode.export()
        replay(trace)
        trace["events"][-1]["scene"]["q"][3] += .1
        with self.assertRaisesRegex(ValueError, "3D scene divergence"):
            replay(trace)

    def test_side_contact_does_not_create_stack(self):
        sim = SimTabletopAdapter()
        bottle, cube = sim.objects["green_bottle"], sim.objects["blue_cube"]
        cube.pos[:2] = [.065, .17]
        sim.step(ActionCommand(), .04)
        self.assertAlmostEqual(bottle.pos[2], bottle.height/2)
        bottle.pos[2] = cube.height + bottle.height/2
        sim.step(ActionCommand(), .04)
        self.assertAlmostEqual(bottle.pos[2], cube.height+bottle.height/2)

    def test_unknown_physics_version_rejected(self):
        with self.assertRaisesRegex(ValueError, "version"):
            replay(dict(example(), physics_version=99))

    def test_legacy_plan_view(self):
        d = example()
        for e in d["events"]:
            e.pop("scene", None)
        self.assertEqual(replay(d)["metrics"]["stable"], 1)


class ForkTests(unittest.IsolatedAsyncioTestCase):
    async def test_branch_api_isolated_and_replayable(self):
        rt = start()
        rt.step_once()
        before = json.dumps(rt.episode.export())
        api = RUAWebServer(rt)
        api._send_http = AsyncMock()
        data = example()
        body = json.dumps(dict(episode=data, disturbance=MOVE, closed_loop=True)).encode()
        with patch.object(rt.hardware, "dispatch_step") as dispatch:
            await api._handle_api(None, "POST", "/v1/episode/replay", body)
            dispatch.assert_not_called()
        self.assertEqual(before, json.dumps(rt.episode.export()))
        _, status, _, raw = api._send_http.await_args.args[:4]
        self.assertEqual(status, 200, raw[:200])
        branch = json.loads(raw)["closed_loop"]
        self.assertTrue(branch["stable"])
        self.assertFalse(branch["fixed_stable"])
        self.assertEqual(branch["recoveries"][0]["detail"], "PUSH_RELOCALIZED")
        self.assertEqual(replay(branch["episode"])["metrics"]["stable"], 1)
        self.assertEqual(branch["other_displacement_mm"]["green_bottle"], 0.)
        commands = lambda d: [e["command"] for e in d["events"] if e["kind"] == "step"]
        original, planned = commands(data), commands(branch["episode"])
        self.assertEqual(planned[:35], original[:35])
        self.assertNotEqual(planned[35:55], original[35:55])
        self.assertFalse(any(c["push_contact"] for c in planned[35:45]))

    def test_no_hardware_or_untrusted_actions(self):
        for kind in ("hardware", "unsupported", "preempt", "stop", "truncated", "no_goal"):
            d = example()
            first = next(e for e in d["events"] if e["kind"] == "step")
            done = next(e for e in d["events"] if e.get("final"))
            if kind == "hardware":
                d["simulation"] = False
            elif kind == "unsupported":
                first["skill"] = done["goal"]["name"] = "save_custom_skill"
            elif kind == "preempt":
                first["phase"] = "push_retreat"
            elif kind == "stop":
                d["events"][0]["kind"] = "stop"
            elif kind == "truncated":
                d["dropped"] = 1
            else:
                done["final"] = False
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                compare(d, MOVE)

    def test_fixed_goal_and_unreachable_fails_without_contact(self):
        b = compare(example(), dict(MOVE, x=.4, y=-.22))["closed_loop"]
        self.assertFalse(b["stable"])
        self.assertEqual(b["outcome"]["detail"], "PUSH_GOAL_OUT_OF_REACH")
        self.assertFalse(any(e["command"]["push_contact"] for e in b["episode"]["events"]
                             if e["kind"] == "step"))

    def test_cannot_fork_idle_or_without_move(self):
        for move in (None, dict(MOVE, tick=90), dict(MOVE, x=float("nan"))):
            with self.assertRaises(ValueError):
                compare(example(), move)


class RecoveryTests(unittest.TestCase):
    def test_repeated_shift_is_bounded_and_cancels_dependents(self):
        rt = start()
        rt.agent.task_queue.append(rt.agent._make_skill("move_home", {}))
        for i in range(80):
            if i in (12, 31, 50):
                rt.inject_disturbance("move_object", dict(MOVE, x=.16 if i != 31 else -.16))
            rt.step_once()
            if not rt.agent.is_busy():
                break
        self.assertEqual(rt.agent.verification_stats["last_detail"], "PUSH_REPLAN_LIMIT")
        self.assertFalse(rt.agent.task_queue)
        self.assertEqual(len([e for e in rt.episode.events if e["kind"] == "recovery"]), 2)

    def test_stop_during_reacquisition(self):
        rt = start()
        for _ in range(35):
            rt.step_once()
        rt.inject_disturbance("move_object", MOVE)
        rt.step_once()
        rt.agent.suspend_active("test", estop=True)
        for _ in range(14):
            rt.step_once()
            self.assertTrue(rt.world.observation["robot"]["estop"])
            self.assertFalse(rt.episode.events[-1]["command"]["push_contact"])
        self.assertFalse(any(e.get("status") == "PASS" for e in rt.episode.events))

    def test_slip_with_exhausted_retries(self):
        rt = start("pick_object")
        for _ in range(150):
            rt.step_once()
            if rt.env.held_object_id:
                break
        task = rt.agent.active_task
        task.retries = task.max_retries
        self.assertTrue(rt.inject_disturbance("force_slip", {})["ok"])
        rt.step_once()
        self.assertFalse(rt.agent.is_busy())
        self.assertEqual(rt.agent.verification_stats["last_detail"], "REGRASP_LIMIT")
        self.assertEqual(replay(rt.episode.export())["results"][-1]["status"], "FAIL")
