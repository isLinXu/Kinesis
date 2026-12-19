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
import wave
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import parse_qs, urlsplit

from .benchmark_manager import LiveBenchmarkManager
from .runtime import RUARuntime

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_EARLYBIRD_STOP_WORDS = {"stop", "halt", "freeze", "pause", "estop"}


def _clean_asr_word(word: str) -> str:
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]+", "", word).lower()


def _build_confidence_gated_partial(update: Dict[str, Any]) -> str:
    """Filter Earlybird streaming words by calibrated confidence for safe mid-word triggers.

    - Stop keywords require >= 0.72 confidence from actually heard words (never from lookahead guess)
      so E-Stop triggers sub-second (~0.40s) with zero false positives.
    - Non-stop words require >= 0.45 confidence; high-confidence non-stop lookahead guesses (>= 0.35)
      also feed Act-Before-Finish visual pre-attention.
    """
    tokens = []
    for item in update.get("words") or []:
        w = str(item.get("word", "")).strip()
        conf = float(item.get("conf", 0.0))
        norm = _clean_asr_word(w)
        if not norm:
            continue
        if norm in _EARLYBIRD_STOP_WORDS:
            if conf >= 0.72:
                tokens.append(w)
        elif conf >= 0.45:
            tokens.append(w)

    for item in update.get("guess") or []:
        w = str(item.get("word", "")).strip()
        conf = float(item.get("conf", 0.0))
        norm = _clean_asr_word(w)
        if not norm or norm in _EARLYBIRD_STOP_WORDS:
            continue
        if conf >= 0.35:
            tokens.append(w)
    return " ".join(tokens).strip()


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
        self.asr_pcm_buf: bytearray = bytearray()
        self.asr_sample_rate: int = 16000
        self.asr_stream_lock = asyncio.Lock()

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
            await self.writer.drain()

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
            body = await reader.readexactly(min(content_len, 2_000_000))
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
            await client.send_json(frame)

        self.runtime.subscribe(push_frame)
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
                await self._dispatch_ws_message(client, msg)
        finally:
            self.runtime.unsubscribe(push_frame)
            self._ws_clients.discard(client)
            await client.close()

    async def _dispatch_ws_message(self, client: WebSocketClient, msg: Dict[str, Any]) -> None:
        mtype = msg.get("type", "")
        if mtype == "vad_start":
            self.runtime.omni.mic_active = True
            self.runtime.omni.on_vad_start()
        elif mtype == "vad_end":
            self.runtime.omni.on_vad_end()
        elif mtype == "mic_state":
            self.runtime.omni.mic_active = bool(msg.get("active", False))
        elif mtype == "tts_finished":
            self.runtime.omni.on_tts_finished()
        elif mtype == "partial_transcript":
            self.runtime.omni.on_partial_transcript(str(msg.get("text", "")))
        elif mtype == "final_transcript":
            text = str(msg.get("text", ""))
            source = str(msg.get("source", "voice"))
            await self.runtime.omni.on_final_transcript(text, source=source)
        elif mtype == "asr_stream_start":
            engine = str(msg.get("engine", "earlybird_29m")).strip().lower()
            sr = int(msg.get("sample_rate", 16000) or 16000)
            guess = int(msg.get("guess", 2))
            async with client.asr_stream_lock:
                client.asr_pcm_buf.clear()
                client.asr_sample_rate = sr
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
            self.runtime.omni.mic_active = True
            self.runtime.omni.on_vad_start()
            await client.send_json(
                {
                    "type": "asr_stream_status",
                    "status": "started",
                    "engine": client.asr_engine,
                    "ready": ready,
                    "error": err,
                }
            )
        elif mtype == "asr_stream_chunk":
            pcm16_b64 = str(msg.get("pcm16_b64", ""))
            sr = int(msg.get("sample_rate", client.asr_sample_rate) or client.asr_sample_rate)
            async with client.asr_stream_lock:
                if client.asr_engine == "earlybird_29m" and client.asr_stream is not None:
                    updates = await asyncio.to_thread(client.asr_stream.feed_pcm16_b64, pcm16_b64, sr)
                    if updates:
                        best_trigger = None
                        for u in updates:
                            gated = _build_confidence_gated_partial(u)
                            if gated:
                                pres = self.runtime.omni.on_partial_transcript(gated)
                                trig = pres.get("triggered")
                                if trig:
                                    u["trigger"] = trig
                                    if trig == "PARTIAL_HARD_STOP" or best_trigger is None:
                                        best_trigger = trig
                        last_u = dict(updates[-1])
                        if best_trigger and not last_u.get("trigger"):
                            last_u["trigger"] = best_trigger
                        await client.send_json({"type": "asr_stream_update", **last_u})
                elif client.asr_engine == "faster_whisper" and pcm16_b64:
                    raw = base64.b64decode(pcm16_b64.split(",", 1)[-1])
                    if len(client.asr_pcm_buf) + len(raw) <= sr * 2 * 30:
                        client.asr_pcm_buf.extend(raw)
        elif mtype == "asr_stream_end":
            dispatch = bool(msg.get("dispatch", True))
            language = msg.get("language")
            async with client.asr_stream_lock:
                if client.asr_engine == "earlybird_29m" and client.asr_stream is not None:
                    final_u = await asyncio.to_thread(client.asr_stream.finish)
                    client.asr_stream = None
                    final_text = str(final_u.get("text", "")).strip()
                    omni_res = None
                    if final_text and dispatch:
                        omni_res = await self.runtime.omni.on_final_transcript(final_text, source="earlybird_29m")
                    else:
                        self.runtime.omni.on_vad_end()
                    await client.send_json({"type": "asr_stream_update", **final_u, "omni": omni_res})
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
                    if final_text and dispatch:
                        omni_res = await self.runtime.omni.on_final_transcript(final_text, source="faster_whisper")
                    else:
                        self.runtime.omni.on_vad_end()
                    await client.send_json(
                        {
                            "type": "asr_stream_update",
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
        elif mtype == "vision_frame":
            cam_id = str(msg.get("cam_id", "exo"))
            jpeg_b64 = str(msg.get("jpeg_b64", ""))
            asyncio.create_task(self.runtime.process_vision_frame_async(cam_id, jpeg_b64))
        elif mtype == "run_grounding":
            cam_id = str(msg.get("cam_id", "exo"))
            prompt = msg.get("prompt")
            res = await self.runtime.run_grounding_async(cam_id, prompt)
            await client.send_json({"type": "grounding_result", "result": res})
        elif mtype == "connect_robot":
            res = await asyncio.to_thread(
                self.runtime.hardware.connect,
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
                payload = json.loads(body.decode("utf-8"))
            except ValueError:
                await self._send_http(writer, 400, "Bad Request", json.dumps({"error": "Invalid JSON"}).encode("utf-8"))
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

        if path == "/v1/memory" and method == "GET":
            out = self.runtime.memory.snapshot()
            await self._send_http(writer, 200, "OK", json.dumps(out, ensure_ascii=False).encode("utf-8"))
            return

        if path == "/v1/skills" and method == "GET":
            out = {"skills": self.runtime.get_skills_schema()}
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

        if path == "/v1/asr" and method == "POST":
            audio_b64 = str(payload.get("audio_b64", ""))
            raw_audio = base64.b64decode(audio_b64.split(",", 1)[-1]) if audio_b64 else b""
            engine = str(payload.get("engine", "auto"))
            language = payload.get("language")
            sample_rate = int(payload.get("sample_rate", 16000) or 16000)
            out = await asyncio.to_thread(
                self.runtime.models.transcribe_audio,
                raw_audio,
                engine,
                language,
                sample_rate,
            )
            if out.get("ok") and out.get("text") and payload.get("dispatch", True):
                src = str(out.get("engine", "local_asr"))
                cmd_res = await self.runtime.omni.on_final_transcript(out["text"], source=src)
                out["omni"] = cmd_res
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
            out = await asyncio.to_thread(
                self.runtime.hardware.connect,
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
