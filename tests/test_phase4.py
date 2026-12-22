"""Goal scheduler, visual isolation, historical replay and transfer boundaries."""
import asyncio
import base64
import json
from pathlib import Path
import time
import tempfile
import cv2
import numpy as np
import unittest
from unittest.mock import AsyncMock, patch

from benchmarks.run_phase4 import PROGRAM, XY, fixture
from rua.config import RUAConfig
from rua.episode import replay
from rua.mission import goals_for, plan
from rua.runtime import RUARuntime
from rua.table_vision import ANCHORS, TableVision, detect
from rua.transfer import assessment, audit, rehearse
from rua.ws_server import RUAWebServer


def runtime():
    return RUARuntime(RUAConfig())


class CameraTests(unittest.IsolatedAsyncioTestCase):
    def test_calibration(self):
        for settings, expected in [({}, "observed"), (dict(skip=[0]), "missing_reference"),
                                   (dict(shift=.022), "reference_error"), (dict(duplicate=True), "ambiguous_tag")]:
            with self.subTest(settings=settings):
                self.assertEqual(detect(fixture(**settings), ANCHORS)["status"], expected)
        with self.assertRaises(ValueError):
            TableVision.configure(dict(enabled=True, anchors=[[0, 0]]*5))
        with self.assertRaises(ValueError):
            TableVision.configure(dict(enabled=True, anchors=[[float("nan"), 0]]*5))

    def test_three_frames_stale_duplicate_and_missing(self):
        vision = TableVision(True)
        obs = detect(fixture(), ANCHORS)
        for at in (1., 1., 1.1, 1.05):
            vision.accept(obs, at, "opencv", None, at)
        self.assertFalse(vision.snapshot(1.1)["objects"])
        vision.accept(obs, 1.2, "opencv", None, 1.2)
        self.assertEqual(len(vision.snapshot(1.21)["objects"]), 5)
        self.assertEqual(vision.snapshot(1.56)["status"], "stale")
        self.assertFalse(vision.snapshot(1.56)["objects"])
        vision.accept(dict(status="missing_reference"), 1.57, "opencv", None, 1.58)
        self.assertFalse(vision.snapshot(1.58)["objects"])
        vision.accept(obs, 1.6, "opencv", None, 2.1)
        self.assertFalse(vision.tracks)

    async def test_camera_feedback_never_relabels_simulation(self):
        rt = runtime()
        rt.table_vision = TableVision(True)
        rt.cameras.configure_slot("exo", "browser_webcam")
        raw = base64.b64encode(fixture()).decode()
        for _ in range(3):
            rt.step_once()
            await rt.process_vision_frame_async("exo", raw)
            await rt._table_job
        world = rt.world_snapshot()
        state = assessment(rt, world, goals_for(PROGRAM, rt.env))
        self.assertEqual(world.sources["objects"], "simulation")
        self.assertEqual(world.observation["objects"]["blue_cube"]["pos"][0], -.05)
        self.assertAlmostEqual(state["table"]["objects"]["blue_cube"][0], XY[10][0], delta=.002)
        self.assertIn("no_backend_camera", state["blockers"])
        self.assertIn("scene_divergence", state["blockers"])
        self.assertFalse(state["motion_authorized"])
        self.assertEqual(state["visual_plan"]["steps"][0]["name"], "inspect_object")
        rt.reset_vision_sync()
        self.assertFalse(rt.world_snapshot().vision["table"]["objects"])

    async def test_opencv_worker_reads_mjpeg_and_expires_on_eof(self):
        rt = runtime()
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td)/"workspace.avi")
            image = cv2.imdecode(np.frombuffer(fixture(), np.uint8), cv2.IMREAD_COLOR)
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25., (1120, 760))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(image)
            writer.release()
            rt.cameras.configure_slot("exo", "opencv", path)
            worker = rt.cameras._workers["exo"]
            try:
                for _ in range(100):
                    data, at = rt.cameras.timed_frame("exo")
                    if data:
                        break
                    await asyncio.sleep(.01)
                self.assertTrue(data)
                result = detect(data, ANCHORS)
                self.assertEqual(len(result["objects"]), 5)
                vision = TableVision(True)
                vision.accept(result, at, "opencv", None, at)
                self.assertEqual(vision.snapshot(at+.36)["status"], "stale")
            finally:
                rt.cameras.close()
                worker._thread.join(timeout=2)

    async def test_discard_inflight_on_source_change(self):
        rt = runtime()
        rt.cameras.configure_slot("exo", "browser_webcam")
        rt.table_vision = TableVision(True)
        async def late(*args):
            rt.reset_vision_sync()
            return dict(status="observed")
        with patch("rua.runtime.asyncio.to_thread", late):
            await rt.read_table(b"jpeg", time.monotonic(), "browser_webcam")
        self.assertIsNone(rt.table_vision.at)

    def test_no_simulated_fill_for_missing_target(self):
        rt = runtime()
        obs = detect(fixture(skip=(10,)), ANCHORS)
        for i in range(3):
            rt.table_vision.accept(obs, i*.1, "opencv", None, i*.1)
        sample = rt.table_vision.snapshot(.2)
        p = plan(goals_for(PROGRAM, rt.env), rt.env, sample["objects"])
        self.assertEqual(p["missing"], ["blue_cube"])
        self.assertFalse(p["steps"])
        with self.assertRaises(ValueError):
            rehearse(sample, PROGRAM, rt.hardware.safety)


class MissionTests(unittest.TestCase):
    def test_invalid_dag_is_atomic(self):
        rt = runtime()
        before = rt.agent.intent_revision
        a, b = PROGRAM["goals"]
        for goals in ([], [a], [a,b,b], [a,dict(b,after=["red_mug"])], [dict(b,name="move_home")]):
            with self.assertRaises(ValueError):
                rt.mission.start(rt, dict(goals=goals))
        self.assertEqual(before, rt.agent.intent_revision)
        self.assertFalse(rt.agent.is_busy())

    def test_dependency_and_occupied_destination(self):
        rt = runtime()
        rules = goals_for(PROGRAM, rt.env)
        positions = dict(blue_cube=[-.1,.2], red_mug=[.33,.14])
        order = plan(rules, rt.env, positions)["steps"]
        self.assertEqual([s["name"] for s in order], ["inspect_object", "pick_and_place", "pick_and_place"])
        rules["red_mug"]["after"] = []
        self.assertEqual(plan(rules, rt.env, positions)["steps"][0]["args"]["obj_id"], "red_mug")
        positions["blue_cube"] = [.33,.14]
        self.assertEqual(plan(rules, rt.env, positions)["satisfied"], ["blue_cube"])

    def test_skip_completed_and_confirm_ten_steps(self):
        rt = runtime()
        rt.inject_disturbance("move_object", dict(obj_id="blue_cube", x=.33, y=.14))
        rt.mission.start(rt, dict(goals=[PROGRAM["goals"][1]]))
        self.assertFalse(rt.agent.is_busy())
        for _ in range(10):
            rt.step_once()
        self.assertEqual(rt.mission.status, "succeeded")
        self.assertEqual(rt.mission.stable, 10)
        self.assertEqual(rt.mission.attempts, {})
        data = rt.episode.export()
        self.assertTrue(replay(data)["missions"][0]["stable"])
        start = next(e for e in data["events"] if e.get("detail") == "START")
        start["goals"]["blue_cube"]["zone_id"] = "coaster_b"
        with self.assertRaisesRegex(ValueError, "Mission evidence"):
            replay(data)

    def test_interrupt_cannot_dispatch_dependent_goal(self):
        rt = runtime()
        rt.mission.start(rt, PROGRAM)
        rt.agent.suspend_active("test")
        rt.step_once()
        self.assertEqual(rt.mission.status, "cancelled")
        self.assertTrue(rt.env.estop_active)
        self.assertFalse(rt.agent.task_queue)
        rt.reset_all()
        self.assertEqual(rt.mission.status, "idle")

    def test_bounded_retry_and_no_unknown_retry(self):
        for failure, status in [("POSTCONDITION_FAILED:test", "RETRY_LIMIT"), ("", "UNVERIFIED")]:
            rt = runtime()
            rt.mission.start(rt, PROGRAM)
            for _ in range(5):
                if rt.mission.status != "running":
                    break
                rt.agent.active_task.failure_reason = failure
                rt.agent.active_task = None
                rt.mission.advance(rt, rt.world_snapshot())
                rt.env.sim_time += .41
                rt.mission.advance(rt, rt.world_snapshot())
            self.assertEqual(rt.mission.reason, status)
            self.assertLessEqual(max(rt.mission.attempts.values()), 3)

    def test_new_source_cancels_motion(self):
        rt = runtime()
        rt.mission.start(rt, PROGRAM)
        w = rt.world_snapshot()
        w.sources["arm"] = "mirror"
        rt.mission.advance(rt, w)
        self.assertEqual(rt.mission.status, "cancelled")
        self.assertTrue(rt.env.estop_active)
        self.assertFalse(rt.agent.has_suspended())

    def test_invalidation_after_verification(self):
        rt = runtime()
        rt.mission.start(rt, PROGRAM)
        changed = False
        for _ in range(1000):
            rt.step_once()
            if not changed and "blue_cube" in rt.mission.satisfied:
                rt.inject_disturbance("move_object", dict(obj_id="blue_cube", x=-.08, y=.14))
                changed = True
            if rt.mission.status != "running":
                break
        self.assertTrue(changed)
        self.assertEqual(rt.mission.status, "succeeded")
        self.assertEqual(rt.mission.replans, 1)
        self.assertEqual(rt.mission.attempts["pick_and_place/red_mug"], 1)
        self.assertEqual(rt.mission.attempts["pick_and_place/blue_cube"], 2)
        self.assertEqual(replay(rt.episode.export())["metrics"]["false_successes"], 0)


class TransferTests(unittest.IsolatedAsyncioTestCase):
    async def test_driver_switch_breaks_demo_and_simulation_queue(self):
        rt = runtime()
        await rt.start_demo("sort_multi_step")
        job = rt._demo_task
        rt.agent.execute_skill_program([{"name":"move_home"}])
        rt.agent.suspend_active("pause")
        self.assertTrue(rt.agent.has_suspended())
        await rt.connect_arm("sim_franka", {})
        await asyncio.gather(job, return_exceptions=True)
        self.assertFalse(rt.agent.has_suspended())
        self.assertFalse(rt._active_demo)
        rt.hardware.driver = object()
        self.assertFalse((await rt.start_demo("sort_multi_step"))["ok"])

    async def test_routes(self):
        rt = runtime()
        api = RUAWebServer(rt)
        api._send_http = AsyncMock()
        async def call(route, payload=None, expected=200):
            await api._handle_api(None, "POST" if payload is not None else "GET", "/v1/"+route,
                                  json.dumps(payload).encode() if payload is not None else b"")
            _, code, _, body = api._send_http.await_args.args[:4]
            self.assertEqual(code, expected, body[:128])
            return json.loads(body)
        self.assertFalse((await call("transfer", PROGRAM))["motion_authorized"])
        await call("transfer/guard", {"enable":True}, 409)
        await call("transfer/rehearse", PROGRAM, 400)
        await call("vision/table", {"enabled": True})
        self.assertTrue((await call("vision/table"))["enabled"])
        state = await call("mission", PROGRAM)
        await call("mission", PROGRAM, 409)
        await call("mission/cancel", {"id":"other"}, 409)
        self.assertEqual((await call("mission"))["status"], "running")
        await call("mission/cancel", {"id":state["id"]})
        self.assertFalse(rt.agent.has_suspended())
        self.assertTrue(rt.agent.motion_blocked)
        await call("mission", PROGRAM, 409)

    def test_audit_blocks_contact_and_corruption(self):
        trace = json.loads((Path(__file__).resolve().parents[1]/"web/inspector-example.json").read_bytes())
        report = audit(trace)
        self.assertFalse(report["motion_authorized"])
        self.assertIn("would_clamp", report["violations"])
        timing = report["tcp_timing"]
        self.assertGreater(timing["duration_s"], timing["original_s"])
        self.assertLessEqual(timing["peak_mps"], report["speed_limit_mps"])
        self.assertLessEqual(timing["peak_step_m"], report["step_limit_m"])
        self.assertEqual(timing["max_waypoint_error_mm"], 0)
        self.assertIn("simulation_contact", report["violations"])
        trace["events"][-1]["state"] = {}
        with self.assertRaises(ValueError):
            audit(trace)
