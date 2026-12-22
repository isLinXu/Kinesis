import asyncio
import unittest
from unittest.mock import AsyncMock

from rua.runtime import RUARuntime


class ExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.r = RUARuntime()
        self.a = self.r.agent
        self.a.llm.plan_with_remote = AsyncMock(return_value=None)

    async def delayed(self):
        self.release = asyncio.Event()
        started = asyncio.Event()

        async def plan(*args, **kwargs):
            started.set()
            await self.release.wait()
            return None

        self.a.llm.plan_with_remote = plan
        pending = asyncio.create_task(self.r.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="test"))
        await started.wait()
        return pending

    async def test_reset_discards_late_plan_and_speech(self):
        pending = await self.delayed()
        self.r.reset_all()
        self.release.set()
        self.assertFalse((await pending)["ok"])
        self.assertIsNone(self.a.active_task)
        self.assertFalse(self.r.omni.drain_tts_events()["tts_items"])

    async def test_stop_and_resume_invalidate_pending(self):
        pending = await self.delayed()
        self.a.suspend_active("stop")
        self.a.resume_suspended()
        self.release.set()
        self.assertFalse((await pending)["ok"])
        self.assertIsNone(self.a.active_task)

    async def test_program_supersedes_pending(self):
        pending = await self.delayed()
        self.a.execute_skill_program([{"name": "move_home"}], is_redirect=True)
        self.release.set()
        self.assertFalse((await pending)["ok"])
        self.assertEqual(self.a.active_task.name, "move_home")
        self.assertFalse(self.a.task_queue)

    async def test_only_explicit_resume(self):
        self.a.suspend_active("stop")
        self.assertFalse((await self.a.plan_and_dispatch("zzzzzz"))["ok"])
        self.assertFalse(self.a.execute_skill_program([{"name": "move_home"}])["ok"])
        self.a.fast_direct_nudge("松开")
        await self.r.omni.on_final_transcript("不要继续", source="test")
        self.assertTrue(self.r.env.estop_active)
        self.assertTrue(self.a.resume_suspended()[0])
        self.assertFalse(self.r.env.estop_active)

    async def test_push_direction_and_distance(self):
        for oid, name in (("blue_cube","蓝块"), ("red_mug","红色马克杯")):
            with self.subTest(oid=oid):
                self.r.reset_all()
                self.r.desktop_robot.pos = [.35, -.22, 0.]
                obj = self.r.env.objects[oid]
                x, y, _ = obj.pos
                await self.a.plan_and_dispatch(f"把{name}往右推12厘米")
                for _ in range(360):
                    self.r.step_once()
                    if self.a.active_task is None:
                        break
                self.assertEqual(self.a.verification_stats["last_status"], "VERIFIED_OK")
                self.assertAlmostEqual(obj.pos[0]-x, .12, delta=.02)
                self.assertAlmostEqual(obj.pos[1], y, delta=.015)

    async def test_blocked_mug_fails_without_sweeping(self):
        await self.a.plan_and_dispatch("把红色马克杯往右推12厘米")
        before = list(self.r.env.objects["red_mug"].pos)
        self.r.step_once()
        self.assertEqual(self.a.verification_stats["last_detail"], "PUSH_APPROACH_BLOCKED")
        self.assertEqual(before, self.r.env.objects["red_mug"].pos)

    async def test_old_audio_cannot_resume_or_pre_attend(self):
        rev = self.a.intent_revision
        self.a.suspend_active("operator")
        self.r.reset_all()
        self.assertTrue(self.a.motion_blocked)
        result = await self.r.omni.on_final_transcript("继续", revision=rev)
        self.assertTrue(result["stale"])
        self.assertTrue(self.a.motion_blocked)
        self.a.resume_suspended()
        self.assertTrue(self.r.omni.on_partial_transcript("抓红杯", revision=rev)["stale"])
        await self.r.omni.on_final_transcript("急停", revision=rev)
        self.assertTrue(self.a.motion_blocked)

    async def test_fast_release_uses_normal_ticks(self):
        self.r.env.gripper = 0.
        self.a.fast_direct_nudge("松开")
        self.assertEqual(self.r.env.sim_time, 0.)
        for _ in range(9):
            self.r.step_once()
        self.assertGreater(self.r.env.gripper, .82)
        self.assertIsNone(self.a.active_task)

    async def test_qa_does_not_replace_pending_plan(self):
        pending = await self.delayed()
        out = await self.r.omni.on_final_transcript("你现在抓的是什么？", source="test")
        self.assertEqual(out["intent"], "READ_ONLY_QA")
        self.release.set()
        self.assertTrue((await pending)["ok"])
        self.assertEqual(self.a.active_task.args["obj_id"], "red_mug")

    async def test_missing_evidence_waits_then_cancels_dependents(self):
        from rua.agent import SkillTask
        self.a.active_task = SkillTask("place_at_pos", {"obj_id": "missing"}, verify_ticks=1)
        self.a.task_queue.append(SkillTask("move_home"))
        for _ in range(9):
            self.r.step_once()
        self.assertEqual(self.a.verification_stats["last_status"], "UNKNOWN")
        self.assertFalse(self.a.task_queue)
        self.assertFalse(self.r.memory.completed_skills)
        self.assertEqual(self.a.verification_stats["recoveries"], 0)

    async def test_push_recovery_uses_remaining_distance_once(self):
        await self.a.plan_and_dispatch("把蓝块往右推12厘米")
        task = self.a.active_task
        before = list(task.args["_start_obj_pos"])
        pos = [before[0] + .06, *before[1:]]
        sample = {"held": None, "obj": {"pos": pos}}
        self.assertTrue(self.a._recover_verification(task, sample, "under"))
        self.assertEqual(task.phase, "push_above")
        self.assertEqual(task.args["_push_origin"], pos)
        self.assertEqual(task.args["_start_obj_pos"], before)
        self.assertFalse(self.a._recover_verification(task, sample, "under"))

    async def test_socket_estop_while_planner_is_waiting(self):
        from unittest.mock import Mock, patch
        from rua.ws_server import RUAWebServer, WebSocketClient

        incoming = asyncio.Queue()
        started, release, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def plan(*args, **kwargs):
            started.set()
            await release.wait()
            return {"intent": "TASK", "skills": [{"name": "move_home"}]}

        async def receive(client):
            if self.r.env.estop_active:
                stopped.set()
            return await incoming.get()

        self.a.llm.plan_with_remote = plan
        server = RUAWebServer(self.r)
        writer = Mock(drain=AsyncMock(), wait_closed=AsyncMock())
        with patch.object(WebSocketClient, "recv_text", new=receive):
            socket = asyncio.create_task(server._handle_websocket(None, writer, {}))
            try:
                incoming.put_nowait('{"type":"final_transcript","text":"把蓝块往右推12厘米"}')
                await asyncio.wait_for(started.wait(), 2)
                incoming.put_nowait('{"type":"estop"}')
                await asyncio.wait_for(stopped.wait(), 2)
                release.set()
                await asyncio.sleep(0)
                self.assertIsNone(self.a.active_task)
                self.assertTrue(self.a.motion_blocked)
            finally:
                release.set()
                incoming.put_nowait(None)
                await asyncio.wait_for(socket, 2)

    async def test_connection_change_discards_old_plan(self):
        pending = await self.delayed()
        await self.r.connect_arm("sim_franka", {})
        self.release.set()
        self.assertTrue((await pending)["stale"])

    async def test_read_only_response_never_dispatches_side_skills(self):
        self.a.llm.plan_with_remote = AsyncMock(return_value={
            "intent": "READ_ONLY_QA", "reply": "只读",
            "skills": [{"name": "move_home"}],
        })
        await self.a.plan_and_dispatch("问答")
        self.assertFalse(self.a.is_busy())
