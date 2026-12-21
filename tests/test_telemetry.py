"""Offline regressions for control-loop isolation and speech delivery."""

import asyncio
import unittest
from unittest.mock import AsyncMock, Mock

from rua.runtime import RUARuntime, _StateStream
from rua.ws_server import WebSocketClient


def state(seq, *items, cancel=False):
    return {
        "seq": seq,
        "audio_out": {
            "active_gen_id": seq, "cancel_tts": cancel,
            "cancel_gen_id": seq if cancel else 0, "tts_items": list(items),
        },
    }


class TelemetryTests(unittest.IsolatedAsyncioTestCase):
    def test_latest_state_keeps_ordered_speech_until_interrupt(self):
        stream = _StateStream()
        stream.offer(state(1, "old"))
        stream.offer(state(2, cancel=True))
        stream.offer(state(3, "one"))
        stream.offer(state(4, "two"))
        latest = state(5)
        stream.offer(latest)
        self.assertEqual(stream.pending["seq"], 5)
        audio = stream.pending["audio_out"]
        self.assertEqual(audio["tts_items"], ["one", "two"])
        self.assertTrue(audio["cancel_tts"])
        self.assertEqual(audio["cancel_gen_id"], 2)
        self.assertEqual(latest, state(5))  # No changes for other subscribers.

    async def test_slow_subscriber_does_not_block_ticks_or_peers(self):
        rt = RUARuntime()
        release = asyncio.Event()
        progressed = asyncio.Event()
        caught_up = asyncio.Event()
        slow_ticks, fast_ticks = [], []

        async def slow(frame):
            slow_ticks.append(frame["seq"])
            if len(slow_ticks) == 1:
                await release.wait()
            else:
                caught_up.set()

        async def fast(frame):
            fast_ticks.append(frame["seq"])
            if len(fast_ticks) == 5:
                progressed.set()

        rt.subscribe(slow)
        rt.subscribe(fast)
        # Count actual loop iterations independently of physics and model latency.
        def step(dt):
            rt._tick_count += 1

        rt.step_once = step
        rt.build_state_frame = lambda **kwargs: state(rt._tick_count)
        await rt.start(preload_models=False)
        try:
            await asyncio.wait_for(progressed.wait(), 10)
            self.assertEqual(slow_ticks, [fast_ticks[0]])
            release.set()
            await asyncio.wait_for(caught_up.wait(), 10)
            self.assertGreaterEqual(slow_ticks[1], fast_ticks[4])
        finally:
            await rt.stop()

    async def test_snapshot_and_shutdown(self):
        rt = RUARuntime()
        rt.omni._enqueue_tts("Hello")
        self.assertFalse(rt.build_state_frame()["audio_out"]["tts_items"])
        frame = rt.build_state_frame(broadcast=True)
        self.assertTrue(frame["audio_out"]["tts_items"])
        self.assertFalse(rt.build_state_frame(broadcast=True)["audio_out"]["tts_items"])
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def blocked(frame):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        rt.subscribe(blocked)
        rt._publish(frame)
        await asyncio.wait_for(started.wait(), 1)
        await rt.stop()
        self.assertTrue(cancelled.is_set())

    async def test_write_timeout_closes_stalled_transport(self):
        writer = Mock()
        writer.drain = AsyncMock(side_effect=asyncio.TimeoutError)
        client = WebSocketClient(asyncio.StreamReader(), writer)
        await client.send_json(state(1))
        await client.send_json(state(2))
        writer.transport.abort.assert_called_once()
        writer.write.assert_called_once()
