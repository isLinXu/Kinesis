#!/usr/bin/env python3
"""Live Verification Suite: DeepSeek Multimodal Vision + Full-Duplex Voice I/O in Kinesis RUA.

Reads the API key strictly from environment (`DEEPSEEK_API_KEY` or `RUA_API_KEY`) —
never stores or echoes secrets in any output report or JSON artifact.

Tests 6 live end-to-end capabilities against `https://api.deepseek.com/v1` (`deepseek-flash`):
  D1. Model & Modality Discovery (`GET /models` -> text + image)
  D2. Dual-View Multimodal Visual Q&A (`/v1/vision/ask` SSE streaming + 16 kHz local TTS)
  D3. Vision-Grounded Cross-Embodiment Planning (Arm + Microduck + Terrain + Unitree Go2)
  D4. Full-Duplex Voice Input -> Local ASR -> DeepSeek Plan -> Physical Execution + 16 kHz TTS Out
  D5. Mid-Task Concurrent Multimodal Visual Q&A (Zero interruption to active Franka task)
  D6. Mid-Stream Barge-In Abort + <20 ms TTS Flush + Safe Fragile 4-Channel E-Stop
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rua.config import RUAConfig
from rua.runtime import RUARuntime
from rua.ws_server import RUAWebServer


BASE_URL = os.environ.get("RUA_API_BASE_URL", "https://api.deepseek.com/v1")
MODEL_ID = os.environ.get("RUA_MODEL", "deepseek-flash")
API_KEY = os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("RUA_API_KEY") or ""


def _make_deepseek_runtime() -> RUARuntime:
    cfg = RUAConfig()
    cfg.llm.mode = "openai_compatible"
    cfg.llm.base_url = BASE_URL
    cfg.llm.model = MODEL_ID
    cfg.llm.api_key = API_KEY
    cfg.llm.timeout_sec = 20.0
    cfg.llm.multimodal_vision = True
    cfg.omni.server_tts_enabled = True
    return RUARuntime(cfg)


def _load_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _ingest_dual_views(rt: RUARuntime) -> None:
    exo_p = ROOT / "docs" / "assets" / "studio_overview.png"
    wr_p = ROOT / "benchmarks" / "results" / "mujoco_frames" / "libero_libero_spatial_wrist.png"
    rt.cameras.ingest_jpeg_b64("exo", _load_b64(exo_p))
    rt.cameras.ingest_jpeg_b64("wrist", _load_b64(wr_p))


def _step_until_idle(rt: RUARuntime, max_ticks: int = 420) -> int:
    ticks = 0
    for _ in range(max_ticks):
        rt.step_once(0.04)
        ticks += 1
        if not rt.agent.is_busy():
            break
    for _ in range(8):
        rt.step_once(0.04)
    return ticks


async def run_all() -> Dict[str, Any]:
    if not API_KEY:
        raise SystemExit("Set DEEPSEEK_API_KEY or RUA_API_KEY in environment before running.")

    results: List[Dict[str, Any]] = []
    rt = _make_deepseek_runtime()

    # ------------------------------------------------------------------
    # D1: Live /models probe (verifying text + image multimodal support)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    probe = rt.llm.probe_models_sync()
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    flash = next((m for m in probe.get("models", []) if m.get("id") == MODEL_ID), None)
    d1_ok = bool(probe.get("ok") and flash and "image" in (flash.get("input_modalities") or []))
    results.append({
        "id": "D1_model_probe",
        "passed": d1_ok,
        "latency_ms": ms,
        "evidence": {
            "model": flash.get("name") if flash else None,
            "input_modalities": flash.get("input_modalities") if flash else None,
            "output_modalities": flash.get("output_modalities") if flash else None,
            "context_window": flash.get("context_window") if flash else None,
        },
    })
    print(f"  [D1_model_probe] {'PASS' if d1_ok else 'FAIL'} ({ms}ms) -> {results[-1]['evidence']}", flush=True)

    # ------------------------------------------------------------------
    # D2: Dual-View Multimodal VQA (SSE Streaming -> 16 kHz Local TTS) via HTTP /v1/vision/ask
    # ------------------------------------------------------------------
    _ingest_dual_views(rt)
    rt.cfg.server.host = "127.0.0.1"
    rt.cfg.server.port = 0
    server = RUAWebServer(rt)
    host, port = await server.start()
    try:
        t0 = time.perf_counter()
        ask_payload = json.dumps({
            "question": "请结合双视角画面简明说明桌面上有哪些机器人或物体，以及需要轻拿轻放的易碎品是什么？",
            "cam_id": "both",
            "speak": True,
        }, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"http://{host}:{port}/v1/vision/ask",
            data=ask_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        raw_resp = await asyncio.to_thread(lambda: urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
        vqa = json.loads(raw_resp)
        ms = round((time.perf_counter() - t0) * 1000.0, 1)

        tts_ev = rt.omni.drain_tts_events()
        tts_items = tts_ev.get("tts_items", [])
        # Synthesize first spoken clause via real local 16 kHz TTS to verify audio output
        first_clause = (vqa.get("clauses") or [vqa.get("answer", "")])[0]
        tts_synth = await asyncio.to_thread(rt.omni.local_tts.synthesize_wav_b64, first_clause)
        ans = str(vqa.get("answer", ""))
        d2_ok = bool(
            vqa.get("ok")
            and vqa.get("images_sent") == 2
            and len(ans) >= 15
            and any(k in ans for k in ("机械臂", "杯", "玻璃", "方块", "鸭", "狗", "桌"))
            and len(tts_items) >= 1
            and bool(tts_synth.get("ok"))
            and len(str(tts_synth.get("audio_wav_b64", ""))) > 1000
        )
        results.append({
            "id": "D2_multimodal_dualview_vqa",
            "passed": d2_ok,
            "latency_ms": ms,
            "evidence": {
                "model": vqa.get("model"),
                "images_sent": vqa.get("images_sent"),
                "ttft_ms": vqa.get("ttft_ms"),
                "clauses": len(vqa.get("clauses") or []),
                "tts_chunks_queued": len(tts_items),
                "tts_wav_duration_s": tts_synth.get("duration_s"),
                "answer_preview": ans[:120],
            },
        })
        print(f"  [D2_multimodal_dualview_vqa] {'PASS' if d2_ok else 'FAIL'} (ttft={vqa.get('ttft_ms')}ms, total={ms}ms, aborted={vqa.get('aborted')}, err={vqa.get('error')}) -> {ans[:100]}", flush=True)

        # ------------------------------------------------------------------
        # D3: Vision-Grounded Cross-Embodiment Planning (Arm + Microduck + Terrain + Go2)
        # ------------------------------------------------------------------
        rt.reset_all()
        _ingest_dual_views(rt)
        t0 = time.perf_counter()
        cmd_text = "把红色马克杯放到B区杯垫，同时让Microduck小黄鸭打个招呼，并把地形切到户外台阶让宇树机器狗爬台阶。"
        plan_res = await rt.omni.on_final_transcript(cmd_text, source="text")
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ticks = _step_until_idle(rt, max_ticks=360)
        d3_ok = bool(
            plan_res.get("ok")
            and "deepseek" in str(plan_res.get("planner", "")).lower()
            and rt.llm.last_multimodal_images == 2
            and rt.env.objects["red_mug"].zone == "coaster_b"
            and rt.terrain.spec.env_id == "outdoor_stairs_ramp"
            and rt.quadruped.get_state().get("gait_mode") in ("climb_stairs", "idle", "trot", "walk_forward")
            and rt.desktop_robot.get_state().get("active_behavior") in ("greet", "idle")
        )
        results.append({
            "id": "D3_vision_multi_embodiment_plan",
            "passed": d3_ok,
            "latency_ms": ms,
            "evidence": {
                "planner": plan_res.get("planner"),
                "images_sent": rt.llm.last_multimodal_images,
                "skills": [s.get("name") for s in plan_res.get("skills", [])],
                "red_mug_zone": rt.env.objects["red_mug"].zone,
                "terrain": rt.terrain.spec.env_id,
                "ticks": ticks,
                "reply": plan_res.get("reply"),
            },
        })
        print(f"  [D3_vision_multi_embodiment_plan] {'PASS' if d3_ok else 'FAIL'} ({ms}ms) -> {results[-1]['evidence']}", flush=True)

        # ------------------------------------------------------------------
        # D4: Full-Duplex Voice In (16 kHz Audio -> Local ASR) -> DeepSeek Plan -> Action + TTS Out
        # ------------------------------------------------------------------
        rt.reset_all()
        _ingest_dual_views(rt)
        # Ensure local Faster-Whisper is loaded before timing the live voice-to-DeepSeek turn
        await asyncio.to_thread(rt.models.load_whisper)
        t0 = time.perf_counter()
        # Generate real 16 kHz Chinese voice command WAV via local TTS (guaranteed real speech signal)
        voice_cmd_tts = await asyncio.to_thread(
            rt.omni.local_tts.synthesize_wav_b64,
            "把蓝色方块放到C区回收盒",
            "zh-CN",
            1.0,
            None,
            240,
        )
        asr_payload = json.dumps({
            "audio_b64": voice_cmd_tts.get("audio_wav_b64", ""),
            "engine": "faster_whisper",
            "language": "zh",
            "dispatch": True,
        }).encode("utf-8")
        req_asr = urllib.request.Request(
            f"http://{host}:{port}/v1/asr",
            data=asr_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        asr_out = json.loads(
            await asyncio.to_thread(lambda: urllib.request.urlopen(req_asr, timeout=30).read().decode("utf-8"))
        )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        ticks = _step_until_idle(rt, max_ticks=360)
        tts_ev4 = rt.omni.drain_tts_events()
        reply4 = str((asr_out.get("omni") or {}).get("reply", ""))
        tts_out4 = await asyncio.to_thread(rt.omni.local_tts.synthesize_wav_b64, reply4) if reply4 else {}
        d4_ok = bool(
            asr_out.get("ok")
            and (asr_out.get("omni") or {}).get("ok")
            and "deepseek" in str((asr_out.get("omni") or {}).get("planner", "")).lower()
            and rt.env.objects["blue_cube"].zone == "recycle_c"
            and len(tts_ev4.get("tts_items", [])) >= 1
            and bool(tts_out4.get("ok"))
        )
        results.append({
            "id": "D4_voice_asr_deepseek_tts_loop",
            "passed": d4_ok,
            "latency_ms": ms,
            "evidence": {
                "asr_text": asr_out.get("text"),
                "planner": (asr_out.get("omni") or {}).get("planner"),
                "blue_cube_zone": rt.env.objects["blue_cube"].zone,
                "reply": reply4,
                "tts_out_duration_s": tts_out4.get("duration_s"),
                "ticks": ticks,
            },
        })
        print(f"  [D4_voice_asr_deepseek_tts_loop] {'PASS' if d4_ok else 'FAIL'} ({ms}ms) -> {results[-1]['evidence']}", flush=True)

        # ------------------------------------------------------------------
        # D5: Mid-Task Concurrent Multimodal Visual Q&A (Zero Task Interruption!)
        # ------------------------------------------------------------------
        rt.reset_all()
        _ingest_dual_views(rt)
        # Start an arm task first
        rt.cfg.llm.mode = "local"
        await rt.omni.on_final_transcript("把蓝色方块放到A区托盘", source="text")
        for _ in range(30):
            rt.step_once(0.04)
        busy_before = rt.agent.is_busy()
        # Enable DeepSeek multimodal VLM and ask a visual question MID-TASK!
        rt.cfg.llm.mode = "openai_compatible"
        t0 = time.perf_counter()
        qa_res = await rt.omni.on_final_transcript("看看画面里桌上有什么物体？回答我就行别停下手里的活", source="voice")
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        busy_after = rt.agent.is_busy()
        active_name = rt.agent.active_task.name if rt.agent.active_task else None
        _step_until_idle(rt, max_ticks=360)
        d5_ok = bool(
            busy_before
            and busy_after
            and active_name == "pick_and_place"
            and qa_res.get("intent") == "READ_ONLY_QA"
            and (qa_res.get("vlm") or {}).get("images_sent", 0) >= 1
            and rt.env.objects["blue_cube"].zone == "tray_a"
        )
        results.append({
            "id": "D5_concurrent_multimodal_vqa_mid_task",
            "passed": d5_ok,
            "latency_ms": ms,
            "evidence": {
                "intent": qa_res.get("intent"),
                "busy_before": busy_before,
                "busy_after": busy_after,
                "active_task": active_name,
                "vlm_images": (qa_res.get("vlm") or {}).get("images_sent"),
                "vlm_ttft_ms": (qa_res.get("vlm") or {}).get("ttft_ms"),
                "blue_cube_final_zone": rt.env.objects["blue_cube"].zone,
                "reply_preview": str(qa_res.get("reply", ""))[:110],
            },
        })
        print(f"  [D5_concurrent_multimodal_vqa_mid_task] {'PASS' if d5_ok else 'FAIL'} ({ms}ms) -> busy={busy_after}, zone={rt.env.objects['blue_cube'].zone}", flush=True)

        # ------------------------------------------------------------------
        # D6: Live Mid-Stream Barge-In Abort + <20 ms TTS Cancel + Fragile 4-Ch E-Stop
        # ------------------------------------------------------------------
        rt.reset_all()
        _ingest_dual_views(rt)
        # Pick up fragile yellow_glass so the robot is actively holding it in mid-air!
        rt.cfg.llm.mode = "local"
        await rt.omni.on_final_transcript("把黄色玻璃杯放到B区杯垫", source="text")
        for _ in range(180):
            rt.step_once(0.04)
            if rt.env.held_object_id == "yellow_glass" and rt.env.ee_pos[2] > 0.14:
                break
        holding_glass = rt.env.held_object_id == "yellow_glass"
        rt.cfg.llm.mode = "openai_compatible"

        # Launch a streaming DeepSeek multimodal visual description in background
        vqa_task = asyncio.create_task(
            rt.ask_vision_vlm_async(
                "请非常详细地分步骤描述当前画面中每一个物体、机器人关节姿态以及工作台布局细节。",
                cam_id="both",
                speak=True,
            )
        )
        # Wait briefly until DeepSeek SSE stream is actively in-flight (0.45s), then BARGE-IN with E-Stop!
        await asyncio.sleep(0.45)

        t_barge = time.perf_counter()
        vad_ev = rt.omni.on_vad_start()
        cancel_ms = round((time.perf_counter() - t_barge) * 1000.0, 3)
        stop_ev = rt.omni.on_partial_transcript("急停！立刻停下！")
        estop_res = await rt.omni.on_final_transcript("急停！立刻停下！", source="voice")
        vqa_res = await vqa_task
        # Step 15 ticks after E-Stop to confirm zero fragile drop
        for _ in range(15):
            rt.step_once(0.04)

        d6_ok = bool(
            holding_glass
            and cancel_ms < 20.0
            and rt.env.estop_active
            and rt.env.held_object_id == "yellow_glass"
            and (vqa_res.get("aborted") or rt.omni.vlm_stream_aborts >= 1 or rt.omni.tts_cancel_count >= 1)
            and estop_res.get("intent") == "HARD_STOP"
        )
        results.append({
            "id": "D6_live_barge_in_stream_abort_estop",
            "passed": d6_ok,
            "latency_ms": cancel_ms,
            "evidence": {
                "holding_glass_before": holding_glass,
                "holding_glass_after_estop": rt.env.held_object_id == "yellow_glass",
                "estop_active": rt.env.estop_active,
                "barge_in_cancel_ms": cancel_ms,
                "partial_trigger": stop_ev.get("trigger"),
                "vlm_aborted": vqa_res.get("aborted"),
                "vlm_stream_aborts": rt.omni.vlm_stream_aborts,
                "tts_cancel_count": rt.omni.tts_cancel_count,
                "vad_tts_cancelled": vad_ev.get("tts_cancelled"),
            },
        })
        print(f"  [D6_live_barge_in_stream_abort_estop] {'PASS' if d6_ok else 'FAIL'} (cancel={cancel_ms}ms) -> {results[-1]['evidence']}", flush=True)
    finally:
        await server.stop()

    passed = sum(1 for r in results if r["passed"])
    summary = {
        "base_url": BASE_URL,
        "model": MODEL_ID,
        "passed": passed,
        "total": len(results),
        "pass_rate_pct": round(100.0 * passed / max(1, len(results)), 1),
        "results": results,
    }
    out_path = ROOT / "benchmarks" / "results" / "deepseek_multimodal_duplex_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DeepSeek Multimodal + Voice Duplex] {passed}/{len(results)} ({summary['pass_rate_pct']}%) -> {out_path.name}", flush=True)
    return summary


if __name__ == "__main__":
    asyncio.run(run_all())
