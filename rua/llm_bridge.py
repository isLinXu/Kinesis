"""Model-agnostic OpenAI-compatible Multimodal VLM/LLM bridge (zero external dependencies).

Supports live hot-swapping between zero-key local planning and any OpenAI-compatible
endpoint (including DeepSeek V4.1-Flash multimodal vision `https://api.deepseek.com/v1`,
GPT-4o, Qwen-VL, vLLM, Ollama) configured at runtime via `/v1/config` or env vars.

Key capabilities:
  1. Multimodal Dual-View Image Grounding: attaches live Exo + Wrist JPEG/PNG frames
     as OpenAI-compatible `image_url` data URIs alongside 4-embodiment 3D scene graphs
     and DINOv2 / Grounding-DINO / JEPA v2 visual telemetry, with automatic text-only
     fallback for text-only models.
  2. Strict JSON Action Planning (`response_format={"type": "json_object"}`): maps
     complex OOD colloquial, negation, conditional, and multi-embodiment utterances
     into verified executable Kinesis skill sequences.
  3. Low-TTFA SSE Streaming Visual Q&A (`answer_multimodal_qa_stream`): streams spoken
     clauses directly into the Omni Full-Duplex TTS queue while supporting sub-20 ms
     abort via `cancel_event` when the user barges in mid-reply.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import LLMConfig


_CLAUSE_SPLIT_RE = re.compile(r"([。！？!?；;\n]+)")


def _detect_image_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


class OpenAICompatibleBridge:
    """Calls any OpenAI-compatible /chat/completions API (multimodal + SSE streaming) via stdlib."""

    SYSTEM_PROMPT = (
        "You are Kinesis RUA v2, a real-time full-duplex multi-embodiment Robot-Using Agent.\n"
        "You receive a structured 3D tabletop scene graph (Franka 7-DOF arm, objects, zones, obstacle, "
        "5-finger DexHand, Pollen/NVIDIA Microduck 15-DOF, Unitree Go2 12-DOF quadruped, active terrain, "
        "operational memory lessons, discourse context, JEPA/DINOv2 vision telemetry), optional live camera images, "
        "and a user utterance.\n"
        "Return STRICT JSON ONLY with schema:\n"
        '{"intent": "TASK"|"READ_ONLY_QA"|"HARD_STOP"|"RESUME"|"DIRECT_NUDGE", '
        '"reply": "<concise spoken Chinese or English reply under 55 chars>", '
        '"skills": [{"name": "<skill_name>", "args": {...}}]}\n'
        "Exact entity IDs:\n"
        "  Objects: red_mug (红色马克杯), blue_cube (蓝色方块), green_bottle (绿色饮料瓶), "
        "yellow_glass (黄色玻璃杯, fragile=true), orange_apple (橙色苹果)\n"
        "  Zones: tray_a (A区托盘), coaster_b (B区杯垫), recycle_c (C区回收盒)\n"
        "  Terrains: optical_lab, outdoor_stairs_ramp, rough_rocks_gravel, warehouse_logistics, home_kitchen, park_grass\n"
        "Valid skills (both high-level semantic skills AND universal open-ended motion synthesis primitives):\n"
        "  Arm Semantic: pick_and_place(obj_id, zone_id), stack_object(obj_id, target_obj_id), "
        "pick_object(obj_id), place_held(zone_id), pour_into(src_obj_id, dst_obj_id), "
        "inspect_object(obj_id), sort_workspace(exclude_obj_ids?), move_home(), release_gripper()\n"
        "  Arm Open-Ended Motion Synthesis (use these to invent ANY novel/non-preset physical action!):\n"
        "    - execute_trajectory(label, waypoints=[{pos:[x,y,z], gripper?:0..1, tilt?:-1.1..1.1, hold_s?:0..2, speed?:0.3..1.2, push_contact?:bool}], relative?:bool, repeat?:1..4)\n"
        "      Workspace bounds: x in [-0.46, 0.46], y in [-0.26, 0.26], z in [0.06, 0.46] (table surface z=0.0).\n"
        "    - move_to_pose(pos?:[x,y,z], delta?:[dx,dy,dz], relative_to_obj?:obj_id, offset?:[dx,dy,dz], tilt?:float, gripper?:float)\n"
        "    - place_at_pos(obj_id?, pos:[x,y,z?], label?) — place any object at ANY open tabletop coordinate or relative to another object\n"
        "    - push_object(obj_id, direction?:[dx,dy]|'left'|'right'|'forward'|'backward', target_pos?:[x,y], zone_id?, distance_m?:0.04..0.28)\n"
        "    - draw_shape(shape:'circle'|'square'|'triangle'|'figure8'|'heart'|'star'|'spiral'|'zigzag'|'arc'|'wave'|'nod'|'shake'|'orbit'|'tap'|'scan_table', center?:[x,y,z], around_obj_id?:obj_id, radius?:0.05..0.16, plane?:'xy'|'xz'|'yz', repeat?:1..4, hold_obj_id?:obj_id)\n"
        "    - swap_objects(obj_a, obj_b) — swap two tabletop objects safely\n"
        "    - arrange_line(obj_ids?:[...], formation?:'line'|'column'|'circle', spacing?:0.09..0.16)\n"
        "    - save_custom_skill(name, description?, skills?) / run_custom_skill(name)\n"
        "  DexHand: dexhand_gesture(gesture?, targets?:[6 floats 0..1: pinky,ring,middle,index,thumb_flex,thumb_abd], sequence?:[{targets|gesture, hold_s}], force_limit?, mount?)\n"
        "    [presets: open, power_grasp, pinch, tripod, point, ok, peace, wave, fist, thumbs_up, rock, call_six, count_1..count_5, heart_pinch, piano_wave]\n"
        "  Microduck: desktop_robot_action(action, target?, target_pos?:[x,y], waypoints?:[[x,y],...], head?:[neck,pitch,yaw,roll], beak?:0..1, vel?:[vx,vy,wz], emotion?, duration?)\n"
        "    [actions: greet, nod, shake_head, look_at, walk_to, walk_to_object, follow_waypoints, circle, square, triangle, spin, dance, quack, crouch, curious, stop, home]\n"
        "  Unitree Go2: quadruped_action(action, target_pos?:[x,y], waypoints?:[[x,y],...], vel?:[vx,vy,wz], radius?, duration?)\n"
        "    [actions: stand_up, sit, stand_down, hello, stretch, jump, wiggle, spin, walk_forward, walk_backward, turn_left, turn_right, trot, climb_stairs, patrol, walk_to, follow_waypoints, circle, square, triangle, figure8, stop, home]\n"
        "  Terrain: switch_environment(env_id)\n"
        "  Verify: verify_workspace()\n"
        "Critical Reasoning Rules:\n"
        "1. If the user asks a pure question, refuses action, says '不用动手'/'别碰'/'回答我就行', or asks about a non-existent object "
        "(e.g., purple elephant / banana), return intent='READ_ONLY_QA' and skills=[]. NEVER hallucinate actions.\n"
        "2. Respect double negations and exclusions carefully ('不是不能放'='can place', '除了红杯都放A区', '别动蓝块', '非易碎里最轻的').\n"
        "3. Evaluate conditionals truthfully against live `objects` / `zones` coordinates & properties (weight/mass, distance, fragile, empty zone).\n"
        "4. Resolve anaphora ('它', '手里那个', '刚才动的那个', '老地方') from held_object and discourse context.\n"
        "5. If the user says '别停下'/'don't stop', do NOT return HARD_STOP. Only return HARD_STOP for actual stop commands.\n"
        "6. Decompose cross-embodiment missions into ordered skills (always place switch_environment BEFORE quadruped locomotion).\n"
        "7. For ANY novel, creative, or non-preset physical motion (drawing shapes/letters, tapping, shaking, waving, pushing, arbitrary placement, swapping, arranging, custom finger gestures, custom mobile paths), SYNTHESIZE a concrete safe skill sequence using execute_trajectory / draw_shape / push_object / place_at_pos / move_to_pose or custom embodiment targets/waypoints."
    )

    VQA_SYSTEM_PROMPT = (
        "You are Kinesis RUA v2, a real-time full-duplex embodied robot assistant speaking directly to the operator.\n"
        "You are given live camera view(s) from the robot's Exo/Wrist cameras plus live 3D telemetry.\n"
        "Answer the user's visual or status question accurately, concisely, and naturally in the user's language "
        "(Chinese if asked in Chinese, English if asked in English) in 1–3 short spoken sentences (no markdown bullets, "
        "no emojis, suitable for immediate 16 kHz voice TTS playback). Ground your answer directly in what is visible "
        "in the image(s) and telemetry; mention safety hazards or fragility concisely if relevant."
    )

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.last_status: str = "local_builtin"
        self.last_latency_ms: float = 0.0
        self.last_ttft_ms: float = 0.0
        self.last_multimodal_images: int = 0
        self.last_model_used: str = ""
        self.last_tokens: Dict[str, int] = {}
        self.last_error: str = ""
        self._vision_supported: Dict[str, bool] = {}

    def is_remote_enabled(self) -> bool:
        return self.cfg.mode == "openai_compatible" and bool(self.cfg.resolved_api_key())

    def snapshot(self) -> Dict[str, Any]:
        return {
            "mode": self.cfg.mode,
            "base_url": self.cfg.base_url,
            "model": self.cfg.model,
            "remote_enabled": self.is_remote_enabled(),
            "multimodal_vision": bool(getattr(self.cfg, "multimodal_vision", True)),
            "vision_supported": self._vision_supported.get(self.cfg.model, True),
            "last_status": self.last_status,
            "last_model_used": self.last_model_used or self.cfg.model,
            "last_latency_ms": round(self.last_latency_ms, 1),
            "last_ttft_ms": round(self.last_ttft_ms, 1),
            "last_multimodal_images": self.last_multimodal_images,
            "last_tokens": dict(self.last_tokens),
            "last_error": self.last_error,
        }

    def _build_user_content(
        self,
        text_body: str,
        images: Optional[List[Tuple[str, bytes]]] = None,
    ) -> Tuple[Any, int]:
        use_vision = (
            bool(getattr(self.cfg, "multimodal_vision", True))
            and self._vision_supported.get(self.cfg.model, True)
            and bool(images)
        )
        if not use_vision or not images:
            return text_body, 0

        blocks: List[Dict[str, Any]] = [{"type": "text", "text": text_body}]
        attached = 0
        for label, raw in images[:2]:
            if not raw:
                continue
            mime = _detect_image_mime(raw)
            b64 = base64.b64encode(raw).decode("ascii")
            blocks.append({"type": "text", "text": f"[Camera View: {label}]"})
            blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            attached += 1
        if attached == 0:
            return text_body, 0
        return blocks, attached

    def _post_json(self, payload: Dict[str, Any], api_key: str, timeout: float) -> Dict[str, Any]:
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _sync_call(
        self,
        user_text: str,
        scene_summary: Dict[str, Any],
        images: Optional[List[Tuple[str, bytes]]] = None,
    ) -> Optional[Dict[str, Any]]:
        api_key = self.cfg.resolved_api_key()
        if not api_key:
            return None

        text_body = json.dumps(
            {"scene": scene_summary, "user_utterance": user_text},
            ensure_ascii=False,
        )
        user_content, n_imgs = self._build_user_content(text_body, images)
        t0 = time.perf_counter()

        is_deepseek = "deepseek" in self.cfg.base_url.lower()

        def _make_payload(content_val: Any, json_mode: bool = True, include_effort: bool = True) -> Dict[str, Any]:
            p: Dict[str, Any] = {
                "model": self.cfg.model,
                "temperature": 0.05,
                "max_tokens": 1200,
                "messages": [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
                    {"role": "user", "content": content_val},
                ],
            }
            if is_deepseek and include_effort:
                p["effort"] = "low"
            if json_mode:
                p["response_format"] = {"type": "json_object"}
            return p

        data: Optional[Dict[str, Any]] = None
        try:
            data = self._post_json(_make_payload(user_content, json_mode=True, include_effort=True), api_key, self.cfg.timeout_sec)
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:240]
            # Retry cleanly without image blocks, effort, or response_format if endpoint rejects any
            if exc.code in (400, 422):
                if n_imgs > 0 and ("image" in err_body.lower() or "multimodal" in err_body.lower() or "content" in err_body.lower()):
                    self._vision_supported[self.cfg.model] = False
                    n_imgs = 0
                    user_content = text_body
                try:
                    data = self._post_json(_make_payload(user_content, json_mode=False, include_effort=False), api_key, self.cfg.timeout_sec)
                except Exception as exc2:
                    self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_error = f"{type(exc2).__name__}: {str(exc2)[:160]}"
                    self.last_status = f"remote_fallback:{type(exc2).__name__}"
                    return None
            else:
                self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
                self.last_error = f"HTTP {exc.code}: {err_body}"
                self.last_status = f"remote_fallback:HTTP{exc.code}"
                return None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            self.last_status = f"remote_fallback:{type(exc).__name__}"
            return None

        try:
            self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
            self.last_multimodal_images = n_imgs
            self.last_model_used = str(data.get("model", self.cfg.model))
            usage = data.get("usage") or {}
            self.last_tokens = {
                "prompt": int(usage.get("prompt_tokens", 0) or 0),
                "completion": int(usage.get("completion_tokens", 0) or 0),
                "total": int(usage.get("total_tokens", 0) or 0),
            }
            content = str(data["choices"][0]["message"]["content"]).strip()
            if content.startswith("```"):
                lines = [ln for ln in content.splitlines() if not ln.startswith("```")]
                content = "\n".join(lines).strip()
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end > start:
                content = content[start : end + 1]
            parsed = json.loads(content)
            self.last_error = ""
            mm_tag = f"+vis{n_imgs}" if n_imgs > 0 else ""
            self.last_status = f"remote_ok:{self.last_model_used}{mm_tag}"
            return parsed
        except (KeyError, ValueError, TypeError) as exc:
            self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            self.last_status = f"remote_fallback:{type(exc).__name__}"
            return None

    async def plan_with_remote(
        self,
        user_text: str,
        obs: Dict[str, Any],
        extra_ctx: Optional[Dict[str, Any]] = None,
        images: Optional[List[Tuple[str, bytes]]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.is_remote_enabled():
            self.last_status = "local_builtin"
            return None
        ctx = extra_ctx or {}
        scene_summary = self._build_scene_summary(obs, ctx)
        return await asyncio.to_thread(self._sync_call, user_text, scene_summary, images)

    @staticmethod
    def _build_scene_summary(obs: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "held_object": obs["robot"].get("held_object"),
            "ee_pos": obs["robot"]["ee_pos"],
            "estop_active": obs["robot"].get("estop_active", False),
            "objects": {
                oid: {
                    "name": o["name_zh"],
                    "pos": o["pos"],
                    "zone": o["zone"],
                    "fragile": o["fragile"],
                    "mass": o["mass"],
                }
                for oid, o in obs["objects"].items()
            },
            "zones": {zid: {"name": z["name_zh"], "center": z["center"]} for zid, z in obs["zones"].items()},
            "obstacle": obs["obstacle"],
            "terrain": (ctx.get("environment") or {}).get("env_id", "optical_lab"),
            "dexhand": {
                "mounted": (ctx.get("dexhand") or {}).get("mounted_on_arm", False),
                "gesture": (ctx.get("dexhand") or {}).get("gesture", "open"),
            },
            "microduck": {
                "behavior": (ctx.get("desktop_robot") or {}).get("active_behavior", "idle"),
                "pos": (ctx.get("desktop_robot") or {}).get("pos"),
            },
            "unitree_go2": {
                "gait": (ctx.get("quadruped") or {}).get("gait_mode", "idle"),
                "battery_pct": (ctx.get("quadruped") or {}).get("battery_pct"),
            },
            "memory_lessons": ctx.get("memory_lessons", [])[-6:],
            "discourse": ctx.get("discourse", {}),
            "jepa_safety": ctx.get("jepa_safety", {}),
            "vision_detections": ctx.get("vision_detections", [])[:6],
        }

    def _sync_stream_vqa(
        self,
        question: str,
        scene_summary: Dict[str, Any],
        images: Optional[List[Tuple[str, bytes]]] = None,
        on_clause: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Stream multimodal visual Q&A via SSE with real-time clause callback & instant barge-in abort."""
        api_key = self.cfg.resolved_api_key()
        if not api_key:
            return {"ok": False, "error": "Remote API key not configured"}

        text_body = (
            f"User Question: {question}\n\n"
            f"Live Robot & Scene Telemetry (JSON):\n{json.dumps(scene_summary, ensure_ascii=False)}"
        )
        user_content, n_imgs = self._build_user_content(text_body, images)
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload: Dict[str, Any] = {
            "model": self.cfg.model,
            "temperature": 0.2,
            "max_tokens": 1200,
            "stream": True,
            "messages": [
                {"role": "system", "content": self.VQA_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if "deepseek" in self.cfg.base_url.lower():
            payload["effort"] = "low"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "Accept": "text/event-stream",
            },
            method="POST",
        )

        t0 = time.perf_counter()
        ttft_ms = 0.0
        full_chunks: List[str] = []
        clause_buf = ""
        emitted_clauses: List[str] = []
        aborted = False
        model_used = self.cfg.model

        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                for raw_line in resp:
                    if cancel_event is not None and cancel_event.is_set():
                        aborted = True
                        break
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    if chunk.get("model"):
                        model_used = str(chunk["model"])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    tok = str(delta.get("content") or "")
                    if not tok:
                        continue
                    if ttft_ms <= 0.0:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    full_chunks.append(tok)
                    clause_buf += tok

                    # Flush complete spoken sentence/clause immediately for low-TTFA TTS!
                    parts = _CLAUSE_SPLIT_RE.split(clause_buf)
                    if len(parts) >= 3:
                        complete = ""
                        i = 0
                        while i + 1 < len(parts):
                            seg = (parts[i] + parts[i + 1]).strip()
                            if seg:
                                complete += seg
                                if len(complete) >= 10:
                                    emitted_clauses.append(complete)
                                    if on_clause is not None and not (cancel_event and cancel_event.is_set()):
                                        on_clause(complete)
                                    complete = ""
                            i += 2
                        clause_buf = (complete + (parts[-1] if len(parts) % 2 == 1 else "")).strip()

            # Flush trailing clause if not aborted
            if not aborted and clause_buf.strip():
                rem = clause_buf.strip()
                emitted_clauses.append(rem)
                if on_clause is not None and not (cancel_event and cancel_event.is_set()):
                    on_clause(rem)

            total_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = total_ms
            self.last_ttft_ms = ttft_ms or total_ms
            self.last_multimodal_images = n_imgs
            self.last_model_used = model_used
            self.last_error = ""
            self.last_status = f"remote_vqa_aborted:{model_used}" if aborted else f"remote_vqa_ok:{model_used}+vis{n_imgs}"

            answer = "".join(full_chunks).strip()
            return {
                "ok": bool(answer) or aborted,
                "answer": answer,
                "clauses": emitted_clauses,
                "aborted": aborted,
                "model": model_used,
                "images_sent": n_imgs,
                "ttft_ms": round(self.last_ttft_ms, 1),
                "total_ms": round(total_ms, 1),
            }
        except Exception as exc:
            total_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = total_ms
            self.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            self.last_status = f"remote_vqa_err:{type(exc).__name__}"
            return {
                "ok": False,
                "error": self.last_error,
                "model": self.cfg.model,
                "images_sent": n_imgs,
                "total_ms": round(total_ms, 1),
            }

    async def answer_multimodal_qa_stream(
        self,
        question: str,
        obs: Dict[str, Any],
        extra_ctx: Optional[Dict[str, Any]] = None,
        images: Optional[List[Tuple[str, bytes]]] = None,
        on_clause: Optional[Callable[[str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if not self.is_remote_enabled():
            return {"ok": False, "error": "Remote LLM not enabled"}
        scene_summary = self._build_scene_summary(obs, extra_ctx or {})
        return await asyncio.to_thread(
            self._sync_stream_vqa,
            question,
            scene_summary,
            images,
            on_clause,
            cancel_event,
        )

    def probe_models_sync(self) -> Dict[str, Any]:
        """Probe remote OpenAI-compatible `/models` endpoint (never echoes the API key)."""
        api_key = self.cfg.resolved_api_key()
        if not api_key:
            return {"ok": False, "error": "API key not configured"}
        url = self.cfg.base_url.rstrip("/") + "/models"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"}, method="GET")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=min(10.0, self.cfg.timeout_sec)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [
                {
                    "id": m.get("id"),
                    "name": m.get("name", m.get("id")),
                    "input_modalities": m.get("input_modalities"),
                    "output_modalities": m.get("output_modalities"),
                    "context_window": m.get("context_window"),
                }
                for m in data.get("data", [])
            ]
            return {
                "ok": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "base_url": self.cfg.base_url,
                "models": models,
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            }
