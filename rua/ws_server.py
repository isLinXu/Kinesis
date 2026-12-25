"""Zero-dependency pure Python asyncio HTTP + RFC 6455 WebSocket server.

Exposes:
  - Static 3D Studio UI (/, /style.css, /renderer3d.js, /app.js)
  - Live hot-swap REST API: GET/POST /v1/config
  - Inspection & control REST APIs: /v1/state, /v1/memory, /v1/skills, /v1/command, /v1/disturb, /v1/demo, /v1/reset
  - Real-time 25Hz bidirectional full-duplex stream: WS /ws
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import re
import struct
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .benchmark_manager import LiveBenchmarkManager
from .earlybird_asr import pcm16_bytes_to_float32
from .runtime import RUARuntime
from .episode import replay
from .mission import goals_for
from .table_vision import TableVision
from .transfer import assessment, audit, rehearse
from .counterfactual import compare
from .voice_duplex import (
    AdaptiveVoiceVAD,
    EmbodiedASRNormalizer,
    build_confidence_gated_partial,
)

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _build_confidence_gated_partial(update: Dict[str, Any]) -> str:
    """Delegate to negation-preserving calibrated partial gate in voice_duplex."""
    return build_confidence_gated_partial(update)


def _pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(max(8000, int(sample_rate)))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".bin": "application/octet-stream",
    ".hdr": "application/octet-stream",
    ".xml": "application/xml; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}


class WebSocketClient:
    """Minimal RFC 6455 WebSocket connection wrapper over asyncio streams."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self.closed = False
        self._send_lock = asyncio.Lock()
        self.asr_stream: Any = None
        self.asr_engine: str = "earlybird_29m"
        self.asr_language: Optional[str] = None
        self.asr_pcm_buf: bytearray = bytearray()
        self.asr_sample_rate: int = 16000
        self.asr_last_partial_bytes: int = 0
        self.asr_last_eb_conf: float = 0.0
        self.asr_vad = AdaptiveVoiceVAD(sample_rate=16000)
        self.asr_continuous_open: bool = False
        self.asr_stream_id: int = 0
        self.asr_revision: int = 0
        self.asr_latest_stream_id: int = 0
        self.asr_stream_lock = asyncio.Lock()
        self.asr_queue: "asyncio.Queue[Optional[Dict[str, Any]]]" = asyncio.Queue()

    async def send_json(self, payload: Dict[str, Any]) -> None:
        if self.closed:
            return
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        await self.send_frame(0x1, data)

    async def send_frame(self, opcode: int, payload: bytes) -> None:
        if self.closed:
            return
        length = len(payload)
        header = bytearray()
        header.append(0x80 | (opcode & 0x0F))
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))
        async with self._send_lock:
            if self.closed:
                return
            self.writer.write(bytes(header) + payload)
            try:
                await asyncio.wait_for(self.writer.drain(), timeout=0.5)
            except asyncio.TimeoutError:
                # drain() timed out after write(). Retrying would grow the transport buffer.
                self.closed = True
                self.writer.transport.abort()

    async def recv_text(self) -> Optional[str]:
        while not self.closed:
            try:
                head = await self.reader.readexactly(2)
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                self.closed = True
                return None

            b1, b2 = head[0], head[1]
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F

            try:
                if length == 126:
                    length = struct.unpack("!H", await self.reader.readexactly(2))[0]
                elif length == 127:
                    length = struct.unpack("!Q", await self.reader.readexactly(8))[0]
                mask_key = await self.reader.readexactly(4) if masked else b""
                payload = await self.reader.readexactly(length) if length > 0 else b""
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                self.closed = True
                return None

            if masked and payload:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                self.closed = True
                try:
                    await self.send_frame(0x8, b"")
                except Exception:
                    pass
                return None
            if opcode == 0x9:  # Ping -> Pong
                await self.send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode in (0x1, 0x2):
                return payload.decode("utf-8", errors="replace")
        return None

    async def close(self) -> None:
        self.closed = True
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass


class RUAWebServer:
    """Serves the Kinesis Studio UI, REST APIs, and live WebSocket telemetry."""

    def __init__(self, runtime: RUARuntime, web_dir: Optional[Path] = None) -> None:
        self.runtime = runtime
        self.web_dir = web_dir or (Path(__file__).resolve().parent.parent / "web")
        self._server: Optional[asyncio.AbstractServer] = None
        self._ws_clients: Set[WebSocketClient] = set()
        self._inspector_lock = asyncio.Lock()
        self._visual_lock = asyncio.Lock()
        self.transition_weights = None
        self.object_world = None
        self.contact_world = None
        self.lift_horizon = None
        self.benchmarks = LiveBenchmarkManager(self.web_dir.parent)
        self.benchmarks.set_broadcaster(self._broadcast_ws_json)

    async def _broadcast_ws_json(self, payload: Dict[str, Any]) -> None:
        dead = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    async def start(self, preload_models: bool = True) -> Tuple[str, int]:
        await self.runtime.start(preload_models=preload_models)
        host = self.runtime.cfg.server.host
        port = self.runtime.cfg.server.port
        self._server = await asyncio.start_server(self._handle_connection, host, port)
        sockets = self._server.sockets
        bound_port = sockets[0].getsockname()[1] if sockets else port
        return host, bound_port

    async def stop(self) -> None:
        await self.benchmarks.stop()
        for ws in list(self._ws_clients):
            await ws.close()
        self._ws_clients.clear()
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        await self.runtime.stop()

    async def _read_http_request(
        self, reader: asyncio.StreamReader
    ) -> Optional[Tuple[str, str, Dict[str, str], bytes]]:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except Exception:
            return None

        lines = raw_head.decode("utf-8", errors="replace").split("\r\n")
        if not lines or not lines[0]:
            return None
        parts = lines[0].split(" ")
        if len(parts) < 2:
            return None
        method, path = parts[0].upper(), parts[1]

        headers: Dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        body = b""
        content_len = int(headers.get("content-length", "0") or "0")
        if content_len > 0:
            limit = 32_000_000 if path in ("/v1/episode/replay", "/v1/transfer/audit") else 2_000_000
            if content_len > limit:
                return None
            body = await reader.readexactly(content_len)
        return method, path, headers, body

    async def _send_http(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        body: bytes,
        content_type: str = "application/json; charset=utf-8",
        cache_control: str = "no-store",
    ) -> None:
        resp = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            f"Access-Control-Allow-Headers: Content-Type\r\n"
            f"Cache-Control: {cache_control}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("utf-8") + body
        writer.write(resp)
        await writer.drain()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await self._read_http_request(reader)
            if req is None:
                writer.close()
                return
            method, full_path, headers, body = req
            path = full_path.split("?", 1)[0]

            # WebSocket Upgrade on /ws
            if path == "/ws" and headers.get("upgrade", "").lower() == "websocket":
                await self._handle_websocket(reader, writer, headers)
                return

            if method == "OPTIONS":
                await self._send_http(writer, 204, "No Content", b"", "text/plain")
                writer.close()
                return

            # API Endpoints
            if path.startswith("/v1/"):
                await self._handle_api(writer, method, full_path, body)
                writer.close()
                return

            # Static UI Assets
            await self._handle_static(writer, path)
            writer.close()
        except Exception:
            try:
                writer.close()
            except Exception:
                pass

    async def _handle_websocket(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: Dict[str, str],
    ) -> None:
        ws_key = headers.get("sec-websocket-key", "")
        accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode("utf-8")).digest()).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("utf-8")
        writer.write(handshake)
        await writer.drain()

        client = WebSocketClient(reader, writer)
        self._ws_clients.add(client)

        async def push_frame(frame: Dict[str, Any]) -> None:
            ao = frame.get("audio_out") or {}
            items = ao.get("tts_items") or []
            if items and any(it.get("needs_server_synth") for it in items):
                # Strip needs_server_synth items from sync state frame and stream them async as audio finishes!
                sync_items = []
                for it in items:
                    if it.get("needs_server_synth"):
                        asyncio.create_task(self._synthesize_and_push_tts_chunk(client, dict(it)))
                    else:
                        sync_items.append(it)
                frame = dict(frame)
                frame["audio_out"] = {**ao, "tts_items": sync_items}
            await client.send_json(frame)

        self.runtime.subscribe(push_frame)
        # A planner awaiting the LLM must not block a stop/reset on this socket.
        turns = set()

        def finished(turn):
            turns.discard(turn)
            if not turn.cancelled() and turn.exception():
                asyncio.get_running_loop().call_exception_handler(
                    {"message": "Transcript processing failed", "exception": turn.exception()})

        asr_worker = asyncio.create_task(self._asr_worker_loop(client))
        try:
            # Send initial config + skills + current state immediately
            await client.send_json(
                {
                    "type": "hello",
                    "config": self.runtime.cfg.to_public_dict(),
                    "skills": self.runtime.get_skills_schema(),
                }
            )
            await client.send_json(self.runtime.build_state_frame())

            while True:
                raw_msg = await client.recv_text()
                if raw_msg is None:
                    break
                try:
                    msg = json.loads(raw_msg)
                except ValueError:
                    continue
                mtype = msg.get("type", "")
                if mtype in ("asr_stream_start", "asr_stream_chunk", "asr_continuous_chunk", "asr_stream_end"):
                    # Stamp monotonic stream_id immediately on WS reader so stale queued streams are discarded
                    if mtype == "asr_stream_start":
                        client.asr_latest_stream_id += 1
                    msg = dict(msg)
                    msg["_stream_id"] = client.asr_latest_stream_id
                    msg["_revision"] = self.runtime.agent.intent_revision
                    await client.asr_queue.put(msg)
                elif mtype == "final_transcript":
                    turn = asyncio.create_task(self._dispatch_ws_message(client, msg))
                    turns.add(turn)
                    turn.add_done_callback(finished)
                    await asyncio.sleep(0)  # start in receive order before reading another frame
                else:
                    await self._dispatch_ws_message(client, msg)
        finally:
            for turn in turns:
                turn.cancel()
            if turns:
                await asyncio.gather(*turns, return_exceptions=True)
            await client.asr_queue.put(None)
            asr_worker.cancel()
            try:
                await asr_worker
            except BaseException:
                pass
            self.runtime.unsubscribe(push_frame)
            self._ws_clients.discard(client)
            await client.close()

    async def _synthesize_and_push_tts_chunk(self, client: WebSocketClient, chunk: Dict[str, Any]) -> None:
        """Synthesize 16 kHz local WAV off the event loop and push if gen_id wasn't barged-in."""
        gen_id = int(chunk.get("gen_id", 0))
        if gen_id < self.runtime.omni.tts_generation_id or client.closed:
            return
        synth = await asyncio.to_thread(
            self.runtime.omni.local_tts.synthesize_wav_b64,
            str(chunk.get("text", "")),
            chunk.get("lang"),
            float(chunk.get("rate", self.runtime.cfg.omni.tts_rate)),
        )
        # Drop silently if user barged in while TTS was synthesizing!
        if gen_id < self.runtime.omni.tts_generation_id or client.closed:
            return
        chunk.pop("needs_server_synth", None)
        if synth.get("ok") and synth.get("audio_wav_b64"):
            chunk["audio_wav_b64"] = synth["audio_wav_b64"]
            chunk["sample_rate"] = synth.get("sample_rate", 16000)
            chunk["duration_s"] = synth.get("duration_s", 0.0)
            chunk["synth_ms"] = synth.get("synth_ms", 0.0)
            chunk["tts_engine"] = synth.get("engine", "macos_say_16k")
        await client.send_json({"type": "tts_audio_chunk", **chunk})

    async def _asr_worker_loop(self, client: WebSocketClient) -> None:
        """Per-client non-blocking ASR coroutine with automatic PCM chunk coalescing & stale-stream skip."""
        while not client.closed:
            msg = await client.asr_queue.get()
            if msg is None:
                break
            try:
                mtype = msg.get("type", "")
                sid = int(msg.get("_stream_id", client.asr_latest_stream_id))
                # Discard chunks/ends belonging to a superseded stream immediately
                if mtype in ("asr_stream_chunk", "asr_stream_end") and sid < client.asr_latest_stream_id:
                    continue
                if mtype == "asr_stream_start":
                    client.asr_stream_id = sid
                    await self._dispatch_ws_message(client, msg)
                    continue
                if mtype == "asr_stream_chunk":
                    # Coalesce any back-to-back queued PCM16 chunks so streaming never falls behind real-time
                    sr = int(msg.get("sample_rate", client.asr_sample_rate) or client.asr_sample_rate)
                    b64_first = str(msg.get("pcm16_b64", ""))
                    if "rms_db" in msg or "snr_db" in msg:
                        self.runtime.omni.update_vad_metrics(msg)
                    buf = bytearray(base64.b64decode(b64_first.split(",", 1)[-1])) if b64_first else bytearray()
                    pending_non_chunk: Optional[Dict[str, Any]] = None
                    while not client.asr_queue.empty():
                        nxt = client.asr_queue.get_nowait()
                        if nxt is None:
                            return
                        nxt_sid = int(nxt.get("_stream_id", client.asr_latest_stream_id))
                        if nxt.get("type") == "asr_stream_chunk" and nxt_sid == sid and int(nxt.get("sample_rate", sr) or sr) == sr:
                            nb = str(nxt.get("pcm16_b64", ""))
                            if nb:
                                buf.extend(base64.b64decode(nb.split(",", 1)[-1]))
                            if "rms_db" in nxt or "snr_db" in nxt:
                                self.runtime.omni.update_vad_metrics(nxt)
                        else:
                            pending_non_chunk = nxt
                            break
                    skip_slow_partial = bool(
                        pending_non_chunk is not None
                        and pending_non_chunk.get("type") in ("asr_stream_end", "asr_stream_start")
                    )
                    if buf:
                        await self._ingest_asr_pcm_chunk(
                            client,
                            base64.b64encode(bytes(buf)).decode("ascii"),
                            sr,
                            skip_fw_partial=skip_slow_partial,
                        )
                    if pending_non_chunk is not None:
                        p_sid = int(pending_non_chunk.get("_stream_id", client.asr_latest_stream_id))
                        if pending_non_chunk.get("type") == "asr_stream_start":
                            client.asr_stream_id = p_sid
                            await self._dispatch_ws_message(client, pending_non_chunk)
                        elif p_sid >= client.asr_latest_stream_id:
                            await self._dispatch_ws_message(client, pending_non_chunk)
                else:
                    await self._dispatch_ws_message(client, msg)
            except asyncio.CancelledError:
                break
            except Exception:
                continue

    async def _ingest_asr_pcm_chunk(
        self,
        client: WebSocketClient,
        pcm16_b64: str,
        sr: int,
        skip_fw_partial: bool = False,
    ) -> None:
        """Ingest one streaming PCM16 audio chunk for Earlybird-29M, Faster-Whisper, or Hybrid Bilingual."""
        if not pcm16_b64:
            return
        async with client.asr_stream_lock:
            raw = base64.b64decode(pcm16_b64.split(",", 1)[-1])
            if client.asr_engine in ("faster_whisper", "hybrid_bilingual") and raw:
                if len(client.asr_pcm_buf) + len(raw) <= sr * 2 * 30:
                    client.asr_pcm_buf.extend(raw)

            emitted_eb = False
            if client.asr_engine in ("earlybird_29m", "hybrid_bilingual") and client.asr_stream is not None:
                # Skip Earlybird partial decode only if explicitly locked to non-English
                explicit_non_en = bool(client.asr_language and not str(client.asr_language).lower().startswith("en"))
                if not explicit_non_en:
                    updates = await asyncio.to_thread(client.asr_stream.feed_pcm16_b64, pcm16_b64, sr)
                    if updates:
                        best_trigger = None
                        for u in updates:
                            words = u.get("words") or []
                            if words:
                                client.asr_last_eb_conf = sum(float(w.get("conf", 0.0)) for w in words) / float(len(words))
                            gated = _build_confidence_gated_partial(u)
                            if gated:
                                pres = self.runtime.omni.on_partial_transcript(gated, source="earlybird_29m", revision=client.asr_revision)
                                trig = pres.get("triggered")
                                if trig:
                                    u["trigger"] = trig
                                    if trig == "PARTIAL_HARD_STOP" or best_trigger is None:
                                        best_trigger = trig
                        last_u = dict(updates[-1])
                        if best_trigger and not last_u.get("trigger"):
                            last_u["trigger"] = best_trigger
                        if client.asr_engine == "hybrid_bilingual":
                            last_u["engine"] = "hybrid(earlybird_29m)"
                        await client.send_json({"type": "asr_stream_update", "stream_id": client.asr_stream_id, **last_u})
                        emitted_eb = True

            # Incremental streaming partials for Faster-Whisper (in hybrid_bilingual, Earlybird handles
            # ultra-fast streaming partials and Faster-Whisper runs at most 1 mid-utterance check on
            # sustained non-English/low-conf audio before the single high-accuracy final decode!)
            need_fw_partial = (not skip_fw_partial) and (
                client.asr_engine == "faster_whisper"
                or (
                    client.asr_engine == "hybrid_bilingual"
                    and (
                        (client.asr_language and not str(client.asr_language).lower().startswith("en"))
                        or (not emitted_eb and client.asr_last_partial_bytes == 0 and len(client.asr_pcm_buf) >= int(sr * 2 * 1.4))
                    )
                )
            )
            step_bytes = int(sr * 2 * (1.25 if client.asr_engine == "hybrid_bilingual" else 0.90))
            if (
                need_fw_partial
                and self.runtime.models.models_status["faster_whisper"]["status"] == "ready"
                and (len(client.asr_pcm_buf) - client.asr_last_partial_bytes) >= step_bytes
                and len(client.asr_pcm_buf) >= int(sr * 2 * 0.55)
            ):
                client.asr_last_partial_bytes = len(client.asr_pcm_buf)
                pcm_snap = bytes(client.asr_pcm_buf)
                fw_part = await asyncio.to_thread(
                    self.runtime.models.transcribe_whisper_pcm_partial,
                    pcm_snap,
                    sr,
                    client.asr_language,
                )
                ptext = str(fw_part.get("text", "")).strip()
                if fw_part.get("ok") and ptext:
                    pres = self.runtime.omni.on_partial_transcript(ptext, source="faster_whisper", revision=client.asr_revision)
                    trig = pres.get("triggered")
                    await client.send_json(
                        {
                            "type": "asr_stream_update",
                            "stream_id": client.asr_stream_id,
                            "engine": "hybrid(faster_whisper)" if client.asr_engine == "hybrid_bilingual" else "faster_whisper",
                            "text": ptext,
                            "words": [],
                            "guess": [],
                            "audio_s": fw_part.get("audio_s", round(len(pcm_snap) / max(1, sr * 2), 3)),
                            "step_ms": fw_part.get("inference_ms", 0.0),
                            "language": fw_part.get("language", "auto"),
                            "trigger": trig,
                            "final": False,
                        }
                    )

    async def _dispatch_ws_message(self, client: WebSocketClient, msg: Dict[str, Any]) -> None:
        mtype = msg.get("type", "")
        if self.runtime.agent.motion_blocked and mtype in {"dexhand_command", "desktop_robot_command", "quadruped_command"}:
            await client.send_json({"type": "error", "error": "motion_blocked"})
            return
        if mtype == "vad_start":
            self.runtime.omni.mic_active = True
            res = self.runtime.omni.on_vad_start()
            if res.get("tts_cancelled"):
                await client.send_json({"type": "tts_cancel", "cancel_gen_id": res.get("cancel_gen_id", 0), "barge_in_cancel_ms": res.get("barge_in_cancel_ms", 0.0)})
        elif mtype == "vad_end":
            self.runtime.omni.on_vad_end()
        elif mtype == "vad_metrics":
            self.runtime.omni.update_vad_metrics(msg)
        elif mtype == "mic_state":
            self.runtime.omni.mic_active = bool(msg.get("active", False))
        elif mtype == "tts_started":
            self.runtime.omni.on_tts_started(msg.get("gen_id"), int(msg.get("chunk_idx", 0) or 0))
        elif mtype == "tts_finished":
            self.runtime.omni.on_tts_finished(msg.get("gen_id"), msg.get("chunk_idx"))
        elif mtype == "partial_transcript":
            src = str(msg.get("source", "voice"))
            self.runtime.omni.on_partial_transcript(str(msg.get("text", "")), source=src)
        elif mtype == "final_transcript":
            text = str(msg.get("text", ""))
            source = str(msg.get("source", "voice"))
            await self.runtime.omni.on_final_transcript(text, source=source)
        elif mtype == "asr_stream_start":
            client.asr_revision = msg.get("_revision", self.runtime.agent.intent_revision)
            engine = str(msg.get("engine", "earlybird_29m")).strip().lower()
            sr = int(msg.get("sample_rate", 16000) or 16000)
            guess = int(msg.get("guess", 2))
            language = msg.get("language")
            async with client.asr_stream_lock:
                client.asr_pcm_buf.clear()
                client.asr_sample_rate = sr
                client.asr_language = language
                client.asr_last_partial_bytes = 0
                client.asr_last_eb_conf = 0.0
                if engine in ("earlybird", "earlybird_29m"):
                    client.asr_engine = "earlybird_29m"
                    if self.runtime.models.models_status["earlybird_29m"]["status"] == "unloaded":
                        await asyncio.to_thread(self.runtime.models.load_earlybird)
                    client.asr_stream = self.runtime.models.create_earlybird_stream(guess=guess)
                    ready = client.asr_stream is not None
                    err = "" if ready else (
                        self.runtime.models.models_status["earlybird_29m"].get("error")
                        or "Earlybird-29M is still loading"
                    )
                elif engine in ("hybrid", "hybrid_bilingual", "auto"):
                    client.asr_engine = "hybrid_bilingual"
                    if self.runtime.models.models_status["earlybird_29m"]["status"] == "unloaded":
                        await asyncio.to_thread(self.runtime.models.load_earlybird)
                    if self.runtime.models.models_status["faster_whisper"]["status"] == "unloaded":
                        await asyncio.to_thread(self.runtime.models.load_whisper)
                    client.asr_stream = self.runtime.models.create_earlybird_stream(guess=guess)
                    fw_ready = self.runtime.models.models_status["faster_whisper"]["status"] == "ready"
                    ready = (client.asr_stream is not None) or fw_ready
                    err = "" if ready else "Both Earlybird-29M and Faster-Whisper are still loading"
                else:
                    client.asr_engine = "faster_whisper"
                    client.asr_stream = None
                    if self.runtime.models.models_status["faster_whisper"]["status"] == "unloaded":
                        await asyncio.to_thread(self.runtime.models.load_whisper)
                    ready = self.runtime.models.models_status["faster_whisper"]["status"] == "ready"
                    err = "" if ready else (
                        self.runtime.models.models_status["faster_whisper"].get("error")
                        or "Faster-Whisper is still loading"
                    )
            self.runtime.omni.asr_engine_active = client.asr_engine
            self.runtime.omni.mic_active = True
            vad_res = self.runtime.omni.on_vad_start()
            if vad_res.get("tts_cancelled"):
                await client.send_json({"type": "tts_cancel", "cancel_gen_id": vad_res.get("cancel_gen_id", 0), "barge_in_cancel_ms": vad_res.get("barge_in_cancel_ms", 0.0)})
            await client.send_json(
                {
                    "type": "asr_stream_status",
                    "stream_id": client.asr_stream_id,
                    "status": "started",
                    "engine": client.asr_engine,
                    "ready": ready,
                    "error": err,
                }
            )
        elif mtype == "asr_stream_chunk":
            pcm16_b64 = str(msg.get("pcm16_b64", ""))
            sr = int(msg.get("sample_rate", client.asr_sample_rate) or client.asr_sample_rate)
            if "rms_db" in msg or "snr_db" in msg:
                self.runtime.omni.update_vad_metrics(msg)
            await self._ingest_asr_pcm_chunk(client, pcm16_b64, sr)
        elif mtype == "asr_continuous_chunk":
            # Server-side adaptive VAD + 320ms pre-roll for continuous raw PCM16 streams (headless robots / CLI)
            pcm16_b64 = str(msg.get("pcm16_b64", ""))
            sr = int(msg.get("sample_rate", 16000) or 16000)
            engine = str(msg.get("engine", client.asr_engine or "hybrid_bilingual")).strip().lower()
            language = msg.get("language", client.asr_language)
            if pcm16_b64:
                raw = base64.b64decode(pcm16_b64.split(",", 1)[-1])
                samples = pcm16_bytes_to_float32(raw, sample_rate=sr)
                # Sync sensitivity/endpointing from live config
                client.asr_vad.sensitivity = self.runtime.cfg.omni.vad_sensitivity
                client.asr_vad.silence_ms = float(self.runtime.cfg.omni.vad_silence_ms)
                client.asr_vad.fast_silence_ms = float(self.runtime.cfg.omni.vad_fast_silence_ms)
                short_hint = bool(
                    self.runtime.cfg.omni.smart_endpointing
                    and self.runtime.omni.partial_transcript
                    and len(self.runtime.omni.partial_transcript.split()) <= 4
                    and len(self.runtime.omni.partial_transcript) <= 18
                )
                ev = client.asr_vad.process_frame(
                    samples,
                    tts_active=self.runtime.omni.tts_speaking,
                    short_command_hint=short_hint,
                )
                self.runtime.omni.mic_active = True
                self.runtime.omni.update_vad_metrics(client.asr_vad.telemetry())
                if ev.kind == "speech_start" and ev.audio_samples is not None:
                    client.asr_continuous_open = True
                    client.asr_latest_stream_id += 1
                    client.asr_stream_id = client.asr_latest_stream_id
                    await self._dispatch_ws_message(
                        client,
                        {"type": "asr_stream_start", "_revision": msg.get("_revision"), "engine": engine, "sample_rate": 16000, "guess": 2, "language": language},
                    )
                    pcm_i16 = np.clip(ev.audio_samples * 32767.0, -32768, 32767).astype("<i2").tobytes()
                    await self._ingest_asr_pcm_chunk(client, base64.b64encode(pcm_i16).decode("ascii"), 16000, skip_fw_partial=(client.asr_queue.qsize() >= 4))
                elif ev.kind == "speech_continue" and client.asr_continuous_open and ev.audio_samples is not None:
                    pcm_i16 = np.clip(ev.audio_samples * 32767.0, -32768, 32767).astype("<i2").tobytes()
                    await self._ingest_asr_pcm_chunk(client, base64.b64encode(pcm_i16).decode("ascii"), 16000, skip_fw_partial=(client.asr_queue.qsize() >= 4))
                elif ev.kind == "speech_end" and client.asr_continuous_open:
                    if ev.audio_samples is not None and len(ev.audio_samples) > 0:
                        pcm_i16 = np.clip(ev.audio_samples * 32767.0, -32768, 32767).astype("<i2").tobytes()
                        await self._ingest_asr_pcm_chunk(client, base64.b64encode(pcm_i16).decode("ascii"), 16000, skip_fw_partial=True)
                    client.asr_continuous_open = False
                    await self._dispatch_ws_message(
                        client,
                        {"type": "asr_stream_end", "dispatch": True, "language": language, "endpoint_reason": ev.reason},
                    )
        elif mtype == "asr_stream_end":
            dispatch = bool(msg.get("dispatch", True))
            language = msg.get("language", client.asr_language)
            async with client.asr_stream_lock:
                if client.asr_engine == "earlybird_29m" and client.asr_stream is not None:
                    final_u = await asyncio.to_thread(client.asr_stream.finish)
                    client.asr_stream = None
                    final_text = EmbodiedASRNormalizer.normalize(str(final_u.get("text", "")).strip(), source="earlybird_29m")
                    final_u["text"] = final_text
                    omni_res = None
                    if final_text and dispatch and client.asr_stream_id == client.asr_latest_stream_id:
                        omni_res = await self.runtime.omni.on_final_transcript(
                            final_text, source="earlybird_29m", revision=client.asr_revision)
                    else:
                        self.runtime.omni.on_vad_end()
                    await client.send_json({"type": "asr_stream_update", "stream_id": client.asr_stream_id, **final_u, "omni": omni_res})
                elif client.asr_engine == "hybrid_bilingual":
                    eb_u = None
                    if client.asr_stream is not None:
                        eb_u = await asyncio.to_thread(client.asr_stream.finish)
                        client.asr_stream = None
                    pcm_bytes = bytes(client.asr_pcm_buf)
                    client.asr_pcm_buf.clear()
                    sr = client.asr_sample_rate
                    eb_text = str((eb_u or {}).get("text", "")).strip()
                    eb_words = (eb_u or {}).get("words") or []
                    eb_avg_conf = (
                        sum(float(w.get("conf", 0.0)) for w in eb_words) / float(len(eb_words))
                        if eb_words else 0.0
                    )
                    # Route to Faster-Whisper when language is ZH, Earlybird is empty, or EN confidence is weak (<0.68)
                    # Also route to Whisper if Earlybird has suspicious short/low-conf output on non-English audio
                    prefer_whisper = bool(
                        (language and not str(language).lower().startswith("en"))
                        or not eb_text
                        or eb_avg_conf < 0.72
                    )
                    chosen_engine = "earlybird_29m"
                    final_text = EmbodiedASRNormalizer.normalize(eb_text, source="earlybird_29m")
                    step_ms = float((eb_u or {}).get("step_ms", 0.0))
                    detected_lang = "en"
                    err_str = ""
                    if prefer_whisper and len(pcm_bytes) >= 640 and self.runtime.models.models_status["faster_whisper"]["status"] == "ready":
                        wav_bytes = _pcm16_to_wav_bytes(pcm_bytes, sample_rate=sr)
                        fw_res = await asyncio.to_thread(self.runtime.models.transcribe_whisper_wav, wav_bytes, language)
                        if fw_res.get("ok") and fw_res.get("text"):
                            chosen_engine = "faster_whisper"
                            final_text = str(fw_res["text"]).strip()
                            step_ms = float(fw_res.get("inference_ms", 0.0))
                            detected_lang = str(fw_res.get("language", "auto"))
                        else:
                            err_str = str(fw_res.get("error", ""))
                    omni_res = None
                    if final_text and dispatch and client.asr_stream_id == client.asr_latest_stream_id:
                        omni_res = await self.runtime.omni.on_final_transcript(
                            final_text, source=chosen_engine, revision=client.asr_revision)
                    else:
                        self.runtime.omni.on_vad_end()
                    await client.send_json(
                        {
                            "type": "asr_stream_update",
                            "stream_id": client.asr_stream_id,
                            "engine": f"hybrid({chosen_engine})",
                            "text": final_text,
                            "words": eb_words if chosen_engine == "earlybird_29m" else [],
                            "guess": [],
                            "audio_s": round(len(pcm_bytes) / max(1, sr * 2), 3),
                            "step_ms": round(step_ms, 1),
                            "language": detected_lang,
                            "final": True,
                            "omni": omni_res,
                            "error": err_str,
                        }
                    )
                elif client.asr_engine == "faster_whisper":
                    pcm_bytes = bytes(client.asr_pcm_buf)
                    client.asr_pcm_buf.clear()
                    sr = client.asr_sample_rate
                    if len(pcm_bytes) >= 640:
                        wav_bytes = _pcm16_to_wav_bytes(pcm_bytes, sample_rate=sr)
                        res = await asyncio.to_thread(
                            self.runtime.models.transcribe_whisper_wav,
                            wav_bytes,
                            language,
                        )
                    else:
                        res = {"ok": True, "engine": "faster_whisper", "text": "", "inference_ms": 0.0}
                    final_text = str(res.get("text", "")).strip() if res.get("ok") else ""
                    omni_res = None
                    if final_text and dispatch and client.asr_stream_id == client.asr_latest_stream_id:
                        omni_res = await self.runtime.omni.on_final_transcript(
                            final_text, source="faster_whisper", revision=client.asr_revision)
                    else:
                        self.runtime.omni.on_vad_end()
                    await client.send_json(
                        {
                            "type": "asr_stream_update",
                            "stream_id": client.asr_stream_id,
                            "engine": "faster_whisper",
                            "text": final_text,
                            "words": [],
                            "guess": [],
                            "audio_s": round(len(pcm_bytes) / max(1, sr * 2), 3),
                            "step_ms": res.get("inference_ms", 0.0),
                            "language": res.get("language", "auto"),
                            "final": True,
                            "omni": omni_res,
                            "error": res.get("error", ""),
                        }
                    )
                else:
                    self.runtime.omni.on_vad_end()
        elif mtype == "estop":
            await self.runtime.omni.on_final_transcript("急停！", source="button")
        elif mtype == "resume":
            await self.runtime.omni.on_final_transcript("继续", source="button")
        elif mtype == "disturbance":
            self.runtime.inject_disturbance(str(msg.get("kind", "")), msg.get("payload", {}))
        elif mtype == "demo":
            await self.runtime.start_demo(str(msg.get("scenario", "")))
        elif mtype == "reset":
            self.runtime.reset_all()
        elif mtype == "update_config":
            updated = self.runtime.apply_config_patch(msg.get("patch", {}))
            await client.send_json({"type": "config", "config": updated})
        elif mtype == "table_frame":
            rt = self.runtime
            if rt.table_vision.enabled and rt.cameras.slots["exo"]["mode"] == "browser_webcam":
                raw = rt.cameras.ingest_jpeg_b64("exo", str(msg.get("jpeg_b64", "")))
                rt._schedule_table(raw, time.monotonic(), "browser_webcam")
        elif mtype == "vision_frame":
            cam_id = str(msg.get("cam_id", "exo"))
            jpeg_b64 = str(msg.get("jpeg_b64", ""))
            asyncio.create_task(self.runtime.process_vision_frame_async(
                cam_id, jpeg_b64, control_seq=msg.get("control_seq"), batch=msg.get("batch"),
                stream=id(client), received_at=time.monotonic()))
        elif mtype == "run_grounding":
            cam_id = str(msg.get("cam_id", "exo"))
            prompt = msg.get("prompt")
            res = await self.runtime.run_grounding_async(cam_id, prompt)
            await client.send_json({"type": "grounding_result", "result": res})
        elif mtype == "connect_robot":
            res = await self.runtime.connect_arm(
                str(msg.get("driver", "sim_franka")),
                msg.get("params", {}),
            )
            await client.send_json({"type": "hardware_event", "result": res})
        elif mtype == "connect_dexhand":
            res = await asyncio.to_thread(
                self.runtime.dexhand.connect,
                str(msg.get("driver", "sim_dexhand")),
                msg.get("params", {}),
            )
            await client.send_json({"type": "hardware_event", "channel": "dexhand", "result": res})
        elif mtype == "dexhand_command":
            res = self.runtime.dexhand.apply_command(msg.get("command", msg))
            await client.send_json({"type": "hardware_event", "channel": "dexhand", "result": res})
        elif mtype == "connect_desktop_robot":
            res = await asyncio.to_thread(
                self.runtime.desktop_robot.connect,
                str(msg.get("driver", "microduck_sim")),
                msg.get("params", {}),
            )
            await client.send_json({"type": "hardware_event", "channel": "desktop_robot", "result": res})
        elif mtype == "desktop_robot_command":
            res = self.runtime.desktop_robot.apply_command(
                msg.get("command", msg),
                scene_objects=self.runtime.env.objects,
                arm_ee_pos=self.runtime.env.ee_pos,
            )
            await client.send_json({"type": "hardware_event", "channel": "desktop_robot", "result": res})
        elif mtype == "connect_quadruped":
            res = await asyncio.to_thread(
                self.runtime.quadruped.connect,
                str(msg.get("driver", "unitree_go2_sim")),
                msg.get("params", {}),
            )
            await client.send_json({"type": "hardware_event", "channel": "quadruped", "result": res})
        elif mtype == "quadruped_command":
            res = self.runtime.quadruped.apply_command(msg.get("command", msg))
            await client.send_json({"type": "hardware_event", "channel": "quadruped", "result": res})
        elif mtype == "set_environment":
            res = self.runtime.set_environment(str(msg.get("env_id", msg.get("environment", "optical_lab"))))
            await client.send_json({"type": "hardware_event", "channel": "environment", "result": res})
        elif mtype == "configure_camera":
            res = await asyncio.to_thread(
                self.runtime.cameras.configure_slot,
                str(msg.get("cam_id", "exo")),
                str(msg.get("mode", "sim_webgl")),
                msg.get("source", 0),
            )
            self.runtime.reset_vision_sync()
            await client.send_json({"type": "hardware_event", "result": res})
        elif mtype == "load_model":
            mname = str(msg.get("model", ""))
            if mname == "dinov2_jepa":
                asyncio.create_task(asyncio.to_thread(self.runtime.models.load_dinov2))
            elif mname == "kinesis_jepa_v2":
                asyncio.create_task(asyncio.to_thread(self.runtime.models.load_jepa_v2))
            elif mname == "grounding_dino":
                asyncio.create_task(asyncio.to_thread(self.runtime.models.load_grounding_dino))
            elif mname == "earlybird_29m":
                asyncio.create_task(asyncio.to_thread(self.runtime.models.load_earlybird))
            elif mname == "faster_whisper":
                asyncio.create_task(asyncio.to_thread(self.runtime.models.load_whisper))
        elif mtype == "bench_run":
            await self.benchmarks.start_single(
                suite=str(msg.get("suite", "")),
                task=str(msg.get("task", "")),
                episode=int(msg.get("episode", 0)),
                size=int(msg.get("size", 256)),
                frame_stride=int(msg.get("frame_stride", 2)),
                pace_ms=int(msg.get("pace_ms", 25)),
            )
        elif mtype == "bench_run_batch":
            await self.benchmarks.start_batch(
                items=list(msg.get("items", [])),
                size=int(msg.get("size", 256)),
                frame_stride=int(msg.get("frame_stride", 2)),
                pace_ms=int(msg.get("pace_ms", 20)),
            )
        elif mtype == "bench_stop":
            await self.benchmarks.stop()

    async def _handle_api(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        full_path: str,
        body: bytes,
    ) -> None:
        parsed_url = urlsplit(full_path)
        path = parsed_url.path
        query = parse_qs(parsed_url.query)
        payload: Dict[str, Any] = {}
        if body:
            try:
                if path in ("/v1/episode/replay", "/v1/transfer/audit"):
                    payload = await asyncio.to_thread(json.loads, body)
                else:
                    payload = json.loads(body.decode("utf-8"))
            except ValueError:
                await self._send_http(writer, 400, "Bad Request", json.dumps({"error": "Invalid JSON"}).encode("utf-8"))
                return

        if method == "POST" and self.runtime.agent.motion_blocked and path in {
            "/v1/dexhand/command", "/v1/desktop_robot/command", "/v1/quadruped/command"
        }:
            await self._send_http(writer, 409, "Conflict", b'{"ok":false,"error":"motion_blocked"}')
            return

        routes = {("/v1/transfer/observe", "GET"), ("/v1/transfer/observe", "POST"),
                  ("/v1/mission", "GET"), ("/v1/mission", "POST"), ("/v1/mission/cancel", "POST"),
                  ("/v1/transfer", "GET"), ("/v1/transfer", "POST"), ("/v1/vision/table", "POST"),
                  ("/v1/vision/table", "GET"), ("/v1/transfer/guard", "POST")}
        if (path, method) in routes:
            rt = self.runtime
            try:
                if not isinstance(payload, dict):
                    raise ValueError("Expected JSON object")
                if path == "/v1/transfer/observe":
                    if method == "GET":
                        result = rt.observation_report(full=True)
                    elif payload.get("action") == "stop":
                        if rt.trial:
                            rt.trial.stop("operator_cancelled")
                        result = rt.observation_report()
                    elif payload.get("action") == "start":
                        result = rt.begin_observation(payload["target"])
                    else:
                        raise ValueError("Expected start or stop")
                elif path == "/v1/mission":
                    result = rt.mission.start(rt, payload) if method == "POST" else rt.mission.snapshot()
                elif path == "/v1/mission/cancel":
                    if rt.mission.status != "running" or payload.get("id") != rt.mission.id:
                        raise RuntimeError("No matching active mission")
                    rt.mission.cancel(rt)
                    result = rt.mission.snapshot()
                elif path == "/v1/transfer/guard":
                    state = assessment(rt, rt.world_snapshot())
                    if (payload != {"enable": True} or state["arm"] != "franka_feedback"
                            or state["peer"] not in ("hil", "physical_declared")
                            or set(state["blockers"]) - {"nonphysical_or_unknown_peer", "no_goals", "scene_divergence", "no_camera_profile"}):
                        raise RuntimeError("Require synchronized Franka and backend camera references")
                    rt.reference_guard = True
                    result = {"reference_guard": True, "motion_authorized": False}
                elif path == "/v1/vision/table":
                    if method == "POST":
                        if rt.reference_guard:
                            raise RuntimeError("Reference guard active")
                        candidate = TableVision.configure(payload)
                        if candidate.profile and (candidate.profile["origin"] != "captured"
                                                  or candidate.profile["device"] != rt.cameras.device_id("exo")):
                            raise ValueError("Profile must match a selected backend camera")
                        if rt.trial:
                            rt.trial.stop("profile_changed")
                        rt.table_vision = candidate
                    result = dict(**rt.table_vision.snapshot(), anchors=rt.table_vision.anchors)
                else:
                    rules = goals_for(payload, rt.env) if method == "POST" else rt.mission.rules
                    result = assessment(rt, rt.world_snapshot(), rules)
                encoded = json.dumps(result, allow_nan=False, ensure_ascii=False).encode()
            except RuntimeError as exc:
                await self._send_http(writer, 409, "Conflict", json.dumps({"error": str(exc)}).encode())
                return
            except (ValueError, TypeError, KeyError, OverflowError, ImportError) as exc:
                await self._send_http(writer, 400, "Bad Request", json.dumps({"error": str(exc)}).encode())
                return
            await self._send_http(writer, 200, "OK", encoded)
            return

        if path in ("/v1/episode/replay", "/v1/transfer/audit", "/v1/transfer/rehearse") and method == "POST":
            # JSON only. No client-provided paths, drivers, policy or executable code.
            if self._inspector_lock.locked():
                await self._send_http(writer, 409, "Conflict", b'{"error":"Replay in progress"}')
                return
            try:
                if path != "/v1/transfer/rehearse":
                    trace = payload["episode"]
                    if len(trace["events"]) > 8192:
                        raise ValueError("Too many events")
                async with self._inspector_lock:
                    if path == "/v1/transfer/rehearse":
                        rt = self.runtime
                        goals_for(payload, rt.env)
                        report = await asyncio.to_thread(rehearse, rt.table_vision.snapshot(), payload,
                                                         rt.hardware.safety, rt.physics,
                                                         getattr(rt.env,"lift_thresholds",None))
                    elif path == "/v1/transfer/audit":
                        report = await asyncio.to_thread(audit, trace, self.runtime.hardware.safety)
                    elif payload.get("closed_loop") is True:
                        report = await asyncio.to_thread(compare, trace, payload.get("disturbance"))
                    else:
                        report = await asyncio.to_thread(replay, trace, perturbation=payload.get("disturbance"))
                    encoded = (await asyncio.to_thread(json.dumps, report, allow_nan=False)).encode()
            except (ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError) as exc:
                await self._send_http(writer, 400, "Bad Request", json.dumps({"error": str(exc)}).encode())
                return
            await self._send_http(writer, 200, "OK", encoded)
            return

        if path == "/v1/world" and method == "GET":
            out = self.runtime.world_snapshot().export()
            await self._send_http(writer, 200, "OK", json.dumps(out, allow_nan=False).encode())
            return

        if path == "/v1/episode" and method == "GET":
            snapshot = self.runtime.episode.export()
            body = await asyncio.to_thread(json.dumps, snapshot, allow_nan=False)
            await self._send_http(writer, 200, "OK", body.encode("utf-8"))
            return

        if path == "/v1/config":
            if method == "GET":
                out = self.runtime.cfg.to_public_dict()
            elif method == "POST":
                out = self.runtime.apply_config_patch(payload)
            else:
                await self._send_http(writer, 405, "Method Not Allowed", b"{}")
                return
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/state" and method == "GET":
            out = self.runtime.build_state_frame()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        # Unified continuous-control and model-driven verification API. These
        # endpoints are simulation-safe by default and never bypass the
        # executor's joint limits or emergency-stop state.
        if path == "/v1/embodied/spaces" and method == "GET":
            out = {
                "spaces": self.runtime.unified_control.spaces(),
                "executors": self.runtime.unified_control.executor_status(),
            }
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/embodied/observation" and method == "GET":
            out = self.runtime.unified_control.observe()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/embodied/step" and method == "POST":
            out = self.runtime.unified_control.step(
                str(payload.get("embodiment", "microduck")),
                payload.get("action", payload),
            )
            await self._send_http(writer, 200 if out.get("ok") else 400,
                                  "OK" if out.get("ok") else "Bad Request",
                                  json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/embodied/dynamics" and method == "POST":
            out = self.runtime.unified_control.load_mujoco(
                str(payload.get("embodiment", "")), str(payload.get("model_path", ""))
            )
            await self._send_http(writer, 200 if out.get("ok") else 400,
                                  "OK" if out.get("ok") else "Bad Request",
                                  json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/embodied/tools" and method == "GET":
            out = {"tools": self.runtime.embodied_tools.schemas()}
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/embodied/tools/call" and method == "POST":
            out = self.runtime.embodied_tools.call(str(payload.get("name", "")), payload.get("args", {}))
            await self._send_http(writer, 200 if out.get("ok") else 400,
                                  "OK" if out.get("ok") else "Bad Request",
                                  json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/memory" and method == "GET":
            out = self.runtime.memory.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/skills" and method == "GET":
            out = {
                "skills": self.runtime.get_skills_schema(),
                "execution": self.runtime.agent.skills.catalog(),
                "custom_skills": self.runtime.agent.custom_skills.list_all(),
            }
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/skills/custom":
            if method == "GET":
                out = {
                    "ok": True,
                    "custom_skills": self.runtime.agent.custom_skills.list_all(),
                    "last_program": list(self.runtime.agent.last_executed_program),
                }
            elif method == "POST":
                cname = str(payload.get("name", "")).strip()
                desc = str(payload.get("description", "")).strip()
                aliases = payload.get("aliases") if isinstance(payload.get("aliases"), list) else None
                raw_prog = payload.get("skills")
                if (not isinstance(raw_prog, list) or not raw_prog) and payload.get("from_last", True):
                    raw_prog = list(self.runtime.agent.last_executed_program)
                try:
                    entry = self.runtime.agent.custom_skills.save(cname, raw_prog or [], description=desc, aliases=aliases)
                    out = {
                        "ok": True,
                        "skill": entry,
                        "custom_skills": self.runtime.agent.custom_skills.list_all(),
                    }
                except ValueError as exc:
                    out = {"ok": False, "error": str(exc)}
            elif method == "DELETE":
                target_id = str(payload.get("id") or payload.get("name") or "").strip()
                deleted = self.runtime.agent.custom_skills.delete(target_id)
                out = {
                    "ok": deleted,
                    "custom_skills": self.runtime.agent.custom_skills.list_all(),
                }
            else:
                await self._send_http(writer, 405, "Method Not Allowed", b"{}")
                return
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/skills/execute" and method == "POST":
            specs = payload.get("skills") if isinstance(payload.get("skills"), list) else []
            if not specs and payload.get("name"):
                specs = [{"name": str(payload["name"]), "args": payload.get("args", {})}]
            label = str(payload.get("label") or payload.get("name") or "开放式自定义动作")
            out = self.runtime.agent.execute_skill_program(
                specs,
                label=label,
                is_redirect=bool(payload.get("redirect", False)),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/command" and method == "POST":
            text = str(payload.get("text", ""))
            source = str(payload.get("source", "api"))
            if payload.get("partial"):
                out = self.runtime.omni.on_partial_transcript(text)
            else:
                out = await self.runtime.omni.on_final_transcript(text, source=source)
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/disturb" and method == "POST":
            out = self.runtime.inject_disturbance(str(payload.get("kind", "")), payload.get("payload", payload))
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/demo" and method == "POST":
            out = await self.runtime.start_demo(str(payload.get("scenario", "")))
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/reset" and method == "POST":
            out = self.runtime.reset_all()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/models" and method == "GET":
            out = self.runtime.models.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/models/load" and method == "POST":
            mname = str(payload.get("model", "dinov2_jepa"))
            if mname == "dinov2_jepa":
                out = await asyncio.to_thread(self.runtime.models.load_dinov2)
            elif mname == "kinesis_jepa_v2":
                out = await asyncio.to_thread(self.runtime.models.load_jepa_v2)
            elif mname == "grounding_dino":
                out = await asyncio.to_thread(self.runtime.models.load_grounding_dino)
            elif mname == "earlybird_29m":
                out = await asyncio.to_thread(self.runtime.models.load_earlybird)
            elif mname == "faster_whisper":
                out = await asyncio.to_thread(self.runtime.models.load_whisper)
            else:
                out = {"error": f"Unknown model: {mname}"}
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/vision/frame" and method == "POST":
            out = await self.runtime.process_vision_frame_async(
                str(payload.get("cam_id", "exo")),
                str(payload.get("jpeg_b64", "")),
                control_seq=payload.get("control_seq"), batch=payload.get("batch"),
            ) or {"ok": False, "note": "Model warming up or busy"}
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/vision/detect" and method == "POST":
            if payload.get("jpeg_b64"):
                self.runtime.cameras.ingest_jpeg_b64(str(payload.get("cam_id", "exo")), str(payload["jpeg_b64"]))
            out = await self.runtime.run_grounding_async(
                str(payload.get("cam_id", "exo")),
                payload.get("prompt"),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/vision/ask" and method == "POST":
            out = await self.runtime.ask_vision_vlm_async(
                question=str(payload.get("question", "请简明描述当前画面中的物体与安全状态。")),
                cam_id=str(payload.get("cam_id", "both")),
                jpeg_b64=payload.get("jpeg_b64"),
                speak=bool(payload.get("speak", True)),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/llm/status" and method == "GET":
            out = self.runtime.llm.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/llm/probe" and method == "POST":
            out = await asyncio.to_thread(self.runtime.llm.probe_models_sync)
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/asr" and method == "POST":
            audio_b64 = str(payload.get("audio_b64", ""))
            raw_audio = base64.b64decode(audio_b64.split(",", 1)[-1]) if audio_b64 else b""
            engine = str(payload.get("engine", "auto"))
            language = payload.get("language")
            sample_rate = int(payload.get("sample_rate", 16000) or 16000)
            revision = self.runtime.agent.intent_revision
            out = await asyncio.to_thread(
                self.runtime.models.transcribe_audio,
                raw_audio,
                engine,
                language,
                sample_rate,
            )
            if out.get("ok") and out.get("text") and payload.get("dispatch", True):
                src = str(out.get("engine", "local_asr"))
                cmd_res = await self.runtime.omni.on_final_transcript(out["text"], source=src, revision=revision)
                out["omni"] = cmd_res
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/tts" and method == "POST":
            text = str(payload.get("text", ""))
            lang = payload.get("lang")
            rate = float(payload.get("rate", self.runtime.cfg.omni.tts_rate) or self.runtime.cfg.omni.tts_rate)
            voice = payload.get("voice")
            pad_ms = int(payload.get("pad_ms", 0) or 0)
            out = await asyncio.to_thread(
                self.runtime.omni.local_tts.synthesize_wav_b64,
                text,
                lang,
                rate,
                voice,
                pad_ms,
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/voice/telemetry" and method == "GET":
            out = self.runtime.omni.get_voice_telemetry()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/hardware" and method == "GET":
            out = {
                "robot": self.runtime.hardware.snapshot(),
                "cameras": self.runtime.cameras.snapshot(),
                "dexhand": self.runtime.dexhand.snapshot(),
                "desktop_robot": self.runtime.desktop_robot.snapshot(),
                "quadruped": self.runtime.quadruped.snapshot(),
                "scan_robot": self.runtime.hardware.scan_hardware(),
                "scan_cameras": self.runtime.cameras.scan_available(),
                "scan_dexhand": self.runtime.dexhand.scan_hardware(),
                "scan_desktop_robot": self.runtime.desktop_robot.scan_hardware(),
                "scan_quadruped": self.runtime.quadruped.scan_hardware(),
            }
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/hardware/robot" and method == "POST":
            out = await self.runtime.connect_arm(
                str(payload.get("driver", "sim_franka")),
                payload.get("params", payload),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/hardware/dexhand" and method == "POST":
            out = await asyncio.to_thread(
                self.runtime.dexhand.connect,
                str(payload.get("driver", "sim_dexhand")),
                payload.get("params", payload),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/dexhand/state" and method == "GET":
            out = self.runtime.dexhand.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/dexhand/command" and method == "POST":
            out = self.runtime.dexhand.apply_command(payload)
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/hardware/desktop_robot" and method == "POST":
            out = await asyncio.to_thread(
                self.runtime.desktop_robot.connect,
                str(payload.get("driver", "microduck_sim")),
                payload.get("params", payload),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/desktop_robot/state" and method == "GET":
            out = self.runtime.desktop_robot.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/desktop_robot/command" and method == "POST":
            out = self.runtime.desktop_robot.apply_command(
                payload,
                scene_objects=self.runtime.env.objects,
                arm_ee_pos=self.runtime.env.ee_pos,
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/hardware/quadruped" and method == "POST":
            out = await asyncio.to_thread(
                self.runtime.quadruped.connect,
                str(payload.get("driver", "unitree_go2_sim")),
                payload.get("params", payload),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/quadruped/state" and method == "GET":
            out = self.runtime.quadruped.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/quadruped/command" and method == "POST":
            out = self.runtime.quadruped.apply_command(payload)
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/environment" and method == "GET":
            out = self.runtime.terrain.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/environment" and method == "POST":
            out = self.runtime.set_environment(str(payload.get("env_id", payload.get("environment", "optical_lab"))))
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/hardware/camera" and method == "POST":
            out = await asyncio.to_thread(
                self.runtime.cameras.configure_slot,
                str(payload.get("cam_id", "exo")),
                str(payload.get("mode", "sim_webgl")),
                payload.get("source", 0),
            )
            self.runtime.reset_vision_sync()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/benchmarks" and method == "GET":
            bench_file = self.web_dir.parent / "benchmarks" / "results" / "latest_benchmark.json"
            if bench_file.is_file():
                await self._send_http(writer, 200, "OK", bench_file.read_bytes(), "application/json; charset=utf-8")
            else:
                await self._send_http(writer, 404, "Not Found", json.dumps({"error": "No benchmark results yet"}).encode("utf-8"))
            return

        if path == "/v1/benchmarks/official" and method == "GET":
            bench_file = self.web_dir.parent / "benchmarks" / "results" / "official_benchmarks.json"
            if bench_file.is_file():
                await self._send_http(writer, 200, "OK", bench_file.read_bytes(), "application/json; charset=utf-8")
            else:
                await self._send_http(writer, 404, "Not Found", json.dumps({"error": "No official benchmark results yet"}).encode("utf-8"))
            return

        if path == "/v1/jepa/benchmark" and method == "GET":
            jepa_file = self.web_dir.parent / "benchmarks" / "results" / "jepa_ablation_benchmark.json"
            if jepa_file.is_file():
                await self._send_http(writer, 200, "OK", jepa_file.read_bytes(), "application/json; charset=utf-8")
            else:
                await self._send_http(writer, 404, "Not Found", json.dumps({"error": "JEPA ablation benchmark not generated yet"}).encode("utf-8"))
            return

        if path == "/v1/jepa/predict" and method == "POST":
            instruction = str(payload.get("instruction", "move the robot arm to the left"))
            opposite = payload.get("opposite_instruction")
            proprio = payload.get("proprio")
            out = await asyncio.to_thread(self.runtime.models.predict_jepa_v2, instruction, opposite, proprio)
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/benchmarks/catalog" and method == "GET":
            out = self.benchmarks.get_catalog()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/benchmarks/run" and method == "POST":
            out = await self.benchmarks.start_single(
                suite=str(payload.get("suite", "")),
                task=str(payload.get("task", "")),
                episode=int(payload.get("episode", 0)),
                size=int(payload.get("size", 256)),
                frame_stride=int(payload.get("frame_stride", 2)),
                pace_ms=int(payload.get("pace_ms", 25)),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/benchmarks/run_batch" and method == "POST":
            out = await self.benchmarks.start_batch(
                items=list(payload.get("items", [])),
                size=int(payload.get("size", 256)),
                frame_stride=int(payload.get("frame_stride", 2)),
                pace_ms=int(payload.get("pace_ms", 20)),
            )
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/benchmarks/stop" and method == "POST":
            out = await self.benchmarks.stop()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/benchmarks/trajectory" and method == "GET":
            key = (query.get("key") or [""])[0]
            bundle = self.benchmarks.load_trajectory(key) if key else None
            if bundle is not None:
                await self._send_http(writer, 200, "OK", json.dumps(bundle, ensure_ascii=False).encode("utf-8"))
            else:
                await self._send_http(writer, 404, "Not Found", json.dumps({"error": f"No cached trajectory for {key}"}).encode("utf-8"))
            return

        if path == "/v1/vision/pick" and method == "POST":
            if self._visual_lock.locked():
                await self._send_http(writer,409,"Conflict",b'{"error":"Visual simulation busy"}')
                return
            async with self._visual_lock:
                try:
                    from .visual_pick import experiment
                    result = await asyncio.to_thread(experiment, payload, self.runtime.models,
                                                     self.transition_weights,self.object_world,self.contact_world,self.lift_horizon)
                    encoded = await asyncio.to_thread(json.dumps, result, allow_nan=False)
                except ImportError:
                    await self._send_http(writer,400,"Bad Request",b'{"error":"Requires MuJoCo, SciPy and OpenCV"}')
                    return
                except (ValueError,TypeError,KeyError) as exc:
                    await self._send_http(writer,400,"Bad Request",json.dumps({"error":str(exc)}).encode())
                    return
                await self._send_http(writer,200,"OK",encoded.encode())
            return

        if path == "/v1/vision/instances" and method == "GET":
            result = await self.runtime.scan_instances((query.get("prompt") or [""])[0].strip())
            await self._send_http(writer, 200, "OK", json.dumps(dict(result, motion_authorized=False), allow_nan=False).encode())
            return

        if path == "/v1/vision/rgbd" and method == "GET":
            face = await asyncio.to_thread(self.runtime.cameras.inspect_rgbd, "exo")
            result = dict(face, frame="camera_optical", motion_authorized=False)
            await self._send_http(writer, 200, "OK", json.dumps(result, allow_nan=False).encode())
            return

        if path in ("/v1/camera/exo.jpg", "/v1/camera/wrist.jpg") and method == "GET":
            cam_id = "exo" if "exo" in path else "wrist"
            jpeg = self.runtime.cameras.get_latest_jpeg(cam_id)
            if jpeg:
                await self._send_http(writer, 200, "OK", jpeg, "image/jpeg")
            else:
                await self._send_http(writer, 404, "Not Found", b"", "text/plain")
            return

        await self._send_http(writer, 404, "Not Found", json.dumps({"error": f"Unknown endpoint {path}"}).encode("utf-8"))

    async def _handle_static(self, writer: asyncio.StreamWriter, path: str) -> None:
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        if ".." in rel:
            await self._send_http(writer, 403, "Forbidden", b"Forbidden", "text/plain")
            return
        file_path = (self.web_dir / rel).resolve()
        if not str(file_path).startswith(str(self.web_dir.resolve())) or not file_path.is_file():
            await self._send_http(writer, 404, "Not Found", b"Not Found", "text/plain")
            return
        mime = MIME_TYPES.get(file_path.suffix.lower(), "application/octet-stream")
        cache = "public, max-age=86400" if (rel.startswith("vendor/") or rel.startswith("assets/")) else "no-store"
        await self._send_http(writer, 200, "OK", file_path.read_bytes(), mime, cache_control=cache)
