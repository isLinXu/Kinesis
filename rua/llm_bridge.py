"""Model-agnostic OpenAI-compatible VLM/LLM bridge (zero external dependencies).

Supports live hot-swapping between zero-key local planning
and any OpenAI-compatible multimodal endpoint configured via /v1/config.
Passes full 4-embodiment state, active terrain, operational memory lessons,
discourse focus, and JEPA safety telemetry with strict JSON parsing.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .config import LLMConfig


class OpenAICompatibleBridge:
    """Calls any OpenAI-compatible /chat/completions API asynchronously via stdlib."""

    SYSTEM_PROMPT = (
        "You are Kinesis RUA v2, a real-time full-duplex multi-embodiment Robot-Using Agent. "
        "Given the live 3D tabletop scene graph (objects, zones, obstacle, Franka arm), "
        "DexHand, NVIDIA Microduck, Unitree Go2 quadruped, active terrain, learned operational memory lessons, "
        "discourse context (last_mentioned_obj/zone, last_disturbed_obj), and user instruction, "
        "return STRICT JSON ONLY with schema:\n"
        '{"intent": "TASK"|"READ_ONLY_QA"|"HARD_STOP"|"RESUME"|"DIRECT_NUDGE", '
        '"reply": "<concise Chinese voice reply under 45 chars>", '
        '"skills": [{"name": "<skill_name>", "args": {...}}]}\n'
        "Valid skills:\n"
        "  Arm: pick_and_place(obj_id, zone_id), stack_object(obj_id, target_obj_id), "
        "pick_object(obj_id), place_held(zone_id), pour_into(src_obj_id, dst_obj_id), "
        "inspect_object(obj_id), sort_workspace(exclude_obj_ids?), move_home(), release_gripper()\n"
        "  DexHand: dexhand_gesture(gesture, force_limit?, mount?)\n"
        "  Microduck: desktop_robot_action(action, target?)\n"
        "  Unitree Go2: quadruped_action(action)\n"
        "  Terrain: switch_environment(env_id)\n"
        "  Verify: verify_workspace()\n"
        "Rules: Respect exclusions/negations, resolve anaphora from held/discourse context, "
        "for fragile objects prefer lower force_limit, and decompose cross-embodiment instructions into ordered skills."
    )

    def __init__(self, cfg: LLMConfig) -> None:
        self.cfg = cfg
        self.last_status: str = "local_builtin"
        self.last_latency_ms: float = 0.0

    def is_remote_enabled(self) -> bool:
        return self.cfg.mode == "openai_compatible" and bool(self.cfg.resolved_api_key())

    def _sync_call(self, user_text: str, scene_summary: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        api_key = self.cfg.resolved_api_key()
        if not api_key:
            return None
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.cfg.model,
            "temperature": 0.1,
            "max_tokens": 450,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"scene": scene_summary, "user_utterance": user_text},
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"].strip()
            if content.startswith("```"):
                lines = [ln for ln in content.splitlines() if not ln.startswith("```")]
                content = "\n".join(lines).strip()
            # Tolerate prose wrapping around a JSON object
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end > start:
                content = content[start : end + 1]
            parsed = json.loads(content)
            self.last_status = f"remote_ok:{self.cfg.model}"
            return parsed
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, OSError) as exc:
            self.last_status = f"remote_fallback:{type(exc).__name__}"
            return None

    async def plan_with_remote(
        self,
        user_text: str,
        obs: Dict[str, Any],
        extra_ctx: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.is_remote_enabled():
            self.last_status = "local_builtin"
            return None
        ctx = extra_ctx or {}
        scene_summary = {
            "held_object": obs["robot"].get("held_object"),
            "ee_pos": obs["robot"]["ee_pos"],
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
            "dexhand_mounted": (ctx.get("dexhand") or {}).get("mounted_on_arm", False),
            "microduck_state": (ctx.get("desktop_robot") or {}).get("active_behavior", "idle"),
            "go2_state": (ctx.get("quadruped") or {}).get("gait_mode", "idle"),
            "memory_lessons": ctx.get("memory_lessons", [])[-6:],
            "discourse": ctx.get("discourse", {}),
            "jepa_safety": ctx.get("jepa_safety", {}),
        }
        return await asyncio.to_thread(self._sync_call, user_text, scene_summary)
