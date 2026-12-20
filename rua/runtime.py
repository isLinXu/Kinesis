"""Real-time async RUA runtime orchestrator & interactive demo scenario runner."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set

from .agent import SKILLS_SCHEMA, DualSpeedAgent
from .config import RUAConfig, load_config
from .desktop_robots import DesktopRobotManager
from .dexterous_hand import DexterousHandManager
from .embodiment import ActionCommand, SimTabletopAdapter
from .jepa import ActionConditionedJEPA
from .llm_bridge import OpenAICompatibleBridge
from .memory import EmbodiedMemory
from .omni_duplex import OmniDuplexEngine
from .quadruped_robot import UnitreeQuadrupedManager
from .real_cameras import RealCameraManager
from .real_models import RealModelHub
from .real_robots import HardwareRobotManager
from .terrains import TerrainEnvironmentManager


class RUARuntime:
    """Owns all 4 RUA layers and drives the 25Hz closed-loop control & telemetry stream."""

    def __init__(self, cfg: Optional[RUAConfig] = None) -> None:
        self.cfg = cfg or load_config()
        self.env = SimTabletopAdapter()
        self.jepa = ActionConditionedJEPA(self.cfg.jepa)
        self.memory = EmbodiedMemory(max_keyframes=self.cfg.agent.memory_max_keyframes)
        self.llm = OpenAICompatibleBridge(self.cfg.llm)
        self.agent = DualSpeedAgent(self.cfg.agent, self.env, self.jepa, self.memory, self.llm)
        self.models = RealModelHub()
        self.cameras = RealCameraManager()
        self.hardware = HardwareRobotManager()
        self.dexhand = DexterousHandManager()
        self.terrain = TerrainEnvironmentManager("optical_lab")
        self.desktop_robot = DesktopRobotManager()
        self.desktop_robot.on_environment_changed(self.terrain)
        self.quadruped = UnitreeQuadrupedManager(self.terrain)
        self.agent.bind_embodiments(
            dexhand=self.dexhand,
            desktop_robot=self.desktop_robot,
            quadruped=self.quadruped,
            terrain=self.terrain,
            on_env_change=self.set_environment,
            models=self.models,
            cameras=self.cameras,
        )
        self.omni = OmniDuplexEngine(
            self.cfg.omni,
            self.env,
            self.jepa,
            self.agent,
            self.memory,
            dexhand=self.dexhand,
            desktop_robot=self.desktop_robot,
            quadruped=self.quadruped,
            terrain=self.terrain,
            on_env_change=self.set_environment,
            llm=self.llm,
            cameras=self.cameras,
            models=self.models,
        )

        self._running: bool = False
        self._loop_task: Optional[asyncio.Task[None]] = None
        self._demo_task: Optional[asyncio.Task[None]] = None
        self._vision_busy: Dict[str, bool] = {"exo": False, "wrist": False}
        self._detect_busy: bool = False
        self._last_cmd_vec: List[float] = [0.0, 0.0, 0.0, 0.0]
        self._active_demo: str = ""
        self._subscribers: Set[Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]] = set()
        self._tick_count: int = 0
        self._actual_hz: float = float(self.cfg.server.control_hz)
        self._last_hz_ts: float = time.perf_counter()
        self._last_hz_ticks: int = 0

        # Record initial baseline frame
        init_obs = self.env.get_observation()
        self.jepa.observe_and_learn(init_obs)
        self.memory.record_observation(init_obs, self.jepa.metrics.to_dict(), "", force=True)
        self.memory.record_event("system", "Kinesis 四层具身引擎初始化完成（Franka 7-DOF + DINOv2/JEPA + Omni 全双工）", 0.0)

    def subscribe(self, cb: Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._subscribers.add(cb)

    def unsubscribe(self, cb: Callable[[Dict[str, Any]], Coroutine[Any, Any, None]]) -> None:
        self._subscribers.discard(cb)

    def reset_all(self) -> Dict[str, Any]:
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
        self._active_demo = ""
        self.env.reset()
        self.jepa = ActionConditionedJEPA(self.cfg.jepa)
        self.agent.jepa = self.jepa
        self.omni.jepa = self.jepa
        self.memory.reset()
        self.agent.reset()
        self.omni.reset()
        self.dexhand.reset()
        self.desktop_robot.reset()
        self.quadruped.reset()
        init_obs = self.env.get_observation()
        self.jepa.observe_and_learn(init_obs)
        self.memory.record_observation(init_obs, self.jepa.metrics.to_dict(), "", force=True)
        self.memory.record_event("system", "工作空间与 JEPA 世界模型已重置", 0.0)
        return self.build_state_frame()

    def set_environment(self, env_id: str) -> Dict[str, Any]:
        """Switch active multi-terrain simulation environment and adapt all mobile embodiments."""
        res = self.terrain.set_environment(env_id)
        if res.get("ok"):
            self.quadruped.on_environment_changed()
            self.desktop_robot.on_environment_changed(self.terrain)
            sp = self.terrain.spec
            self.memory.record_event("environment", f"切换模拟环境至「{sp.name_zh} ({sp.env_id})」", self.env.sim_time)
            res["quadruped"] = self.quadruped.get_state()
            res["desktop_robot"] = self.desktop_robot.get_state()
        return res

    def apply_config_patch(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        self.cfg.apply_patch(patch)
        self.memory.record_event("system", "通过 /v1/config 热更新运行时参数", self.env.sim_time)
        return self.cfg.to_public_dict()

    def inject_disturbance(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        res = self.env.inject_disturbance(kind, payload)
        if res.get("ok"):
            obs = self.env.get_observation()
            # Force immediate JEPA surprise observation on disturbance!
            self.jepa.observe_and_learn(obs, [0.0, 0.0, 0.0, 0.0])
            desc_map = {
                "move_object": f"人为扰动：移动了物体 {payload.get('obj_id', '')}",
                "spawn_obstacle": "人为扰动：注入动态障碍物/人类手部侵入",
                "clear_obstacle": "移除动态障碍物",
                "force_slip": "人为扰动：触发夹爪滑脱事件",
            }
            self.memory.record_event(
                "disturbance",
                desc_map.get(kind, f"扰动: {kind}"),
                self.env.sim_time,
                res,
            )
            # Active Operational Memory: record discourse disturbance focus & distill reusable safety lessons!
            if kind == "move_object":
                oid = str(res.get("obj_id") or payload.get("obj_id", ""))
                if oid:
                    self.memory.note_reference(disturbed_obj_id=oid)
                    ledger = self.memory.object_ledger.get(oid, {})
                    if ledger.get("move_count", 0) >= 1:
                        self.memory.learn_lesson(
                            scope=f"obj:{oid}",
                            rule="high_vigilance",
                            reason="物体发生人为位移，启用高频位姿复核追踪",
                            sim_time=self.env.sim_time,
                            speed_scale=0.88,
                        )
            elif kind == "force_slip":
                dropped = str(res.get("dropped_obj") or "")
                if dropped:
                    self.memory.note_reference(disturbed_obj_id=dropped)
                    self.memory.learn_lesson(
                        scope=f"obj:{dropped}",
                        rule="gentle_grasp",
                        reason="发生夹爪滑脱，自动固化低速柔顺抓取 (0.68×) 与 35% 限力保护",
                        sim_time=self.env.sim_time,
                        speed_scale=0.68,
                        force_limit=0.35,
                        carry_z_bonus=0.04,
                    )
            elif kind == "spawn_obstacle" and payload.get("active", True):
                self.memory.learn_lesson(
                    scope="global",
                    rule="high_arc_transit",
                    reason="检测到动态障碍物侵入，自动抬高搬运安全弧线 (+0.04m)",
                    sim_time=self.env.sim_time,
                    carry_z_bonus=0.04,
                )
        return res

    def step_once(self, dt: float = 0.04) -> Dict[str, Any]:
        """Advance the complete 4-layer RUA closed loop by one control step."""
        obs = self.env.get_observation()
        cmd: ActionCommand = self.agent.tick(obs, dt)
        next_obs = self.env.step(cmd, dt)
        self._last_cmd_vec = [cmd.dx, cmd.dy, cmd.dz, cmd.gripper_cmd]

        # Mirror safe clamped commands to real physical robot driver when connected!
        if self.env.estop_active:
            self.hardware.emergency_stop()
        elif self.hardware.driver is not None and self.hardware.driver.connected:
            self.hardware.dispatch_step(cmd, self.env.joint_angles, self.env.gripper, dt)

        # Advance multi-embodiment channels: Dexterous Hand + Desktop Robot (NVIDIA Microduck)
        held_obj = None
        if self.env.held_object_id and self.env.held_object_id in self.env.objects:
            held_obj = self.env.objects[self.env.held_object_id].to_dict()
        self.dexhand.step(dt, arm_gripper=self.env.gripper, held_object=held_obj, arm_estop=self.env.estop_active)
        self.desktop_robot.step(
            dt,
            scene_objects=self.env.objects,
            arm_ee_pos=self.env.ee_pos,
            arm_estop=self.env.estop_active,
        )
        self.quadruped.step(dt, arm_estop=self.env.estop_active)

        self.jepa.observe_and_learn(next_obs, self._last_cmd_vec)
        self.memory.record_observation(
            next_obs,
            self.jepa.metrics.to_dict(),
            self.agent.active_task_description(),
        )
        self.omni.flush_agent_voice_events()
        self._tick_count += 1
        return next_obs

    async def process_vision_frame_async(self, cam_id: str, b64_jpeg: str) -> Optional[Dict[str, Any]]:
        """Ingest live camera frame (Sim2Real or Real WebCam) and encode via real DINOv2 on MPS."""
        raw = self.cameras.ingest_jpeg_b64(cam_id, b64_jpeg)
        if raw is None or self._vision_busy.get(cam_id, False):
            return None
        if self.models.models_status["dinov2_jepa"]["status"] != "ready":
            return None
        self._vision_busy[cam_id] = True
        try:
            res = await asyncio.to_thread(self.models.encode_vision_jepa, cam_id, raw, self._last_cmd_vec)
            # If real physical camera is active on this slot, fuse real DINOv2 visual surprise!
            slot_mode = self.cameras.slots.get(cam_id, {}).get("mode", "sim_webgl")
            if res and slot_mode != "sim_webgl":
                vs = float(res["visual_surprise"])
                if vs > self.cfg.jepa.surprise_threshold * 1.15:
                    self.jepa.metrics.surprise = max(self.jepa.metrics.surprise, vs)
                    self.jepa.metrics.raw_spike = True
                    self.jepa.metrics.surprise_spike = True
            return res
        finally:
            self._vision_busy[cam_id] = False

    async def run_grounding_async(self, cam_id: str = "exo", prompt: Optional[str] = None) -> Dict[str, Any]:
        """Run REAL Grounding-DINO open-vocabulary detection on latest camera image."""
        if self._detect_busy:
            return {"ok": False, "error": "Detection already running"}
        jpeg = self.cameras.get_latest_jpeg(cam_id)
        if jpeg is None:
            return {"ok": False, "error": f"No camera frame received yet for {cam_id}"}
        self._detect_busy = True
        try:
            res = await asyncio.to_thread(self.models.detect_grounding_dino, cam_id, jpeg, prompt)
            if res.get("ok"):
                labels = [f"{d['label']}({d['score']:.2f})" for d in res["detections"][:4]]
                self.memory.record_event(
                    "vision_grounding",
                    f"Grounding-DINO ({cam_id}, {res['inference_ms']}ms): {', '.join(labels) or '无目标'}",
                    self.env.sim_time,
                )
            return res
        finally:
            self._detect_busy = False

    async def ask_vision_vlm_async(
        self,
        question: str,
        cam_id: str = "both",
        jpeg_b64: Optional[str] = None,
        speak: bool = True,
    ) -> Dict[str, Any]:
        """Run streaming multimodal VLM visual Q&A (e.g. DeepSeek V4.1-Flash) with optional TTS."""
        if not self.llm.is_remote_enabled():
            return {
                "ok": False,
                "error": "Remote multimodal VLM not configured. Set mode=openai_compatible + base_url + api_key via /v1/config.",
            }
        images: List[tuple[str, bytes]] = []
        if jpeg_b64:
            raw = self.cameras.ingest_jpeg_b64("exo" if cam_id == "both" else cam_id, jpeg_b64)
            if raw:
                images.append((cam_id if cam_id != "both" else "exo", raw))
        if not images:
            cams = ("exo", "wrist") if cam_id == "both" else (cam_id,)
            for cid in cams:
                raw_j = self.cameras.get_latest_jpeg(cid)
                if raw_j:
                    images.append((cid, raw_j))

        obs = self.env.get_observation()
        extra_ctx = {
            "environment": self.terrain.snapshot(),
            "dexhand": self.dexhand.get_state(),
            "desktop_robot": self.desktop_robot.get_state(),
            "quadruped": self.quadruped.get_state(),
            "jepa_safety": dict(self.agent.safety_gate_stats),
            "vision_detections": list(getattr(self.models, "latest_detections", {}).get("exo", []))[:6],
        }
        import threading
        cancel_ev = threading.Event()
        self.omni._vlm_cancel_event = cancel_ev
        tag = "VLM-MULTIMODAL"

        def _on_clause(cl: str) -> None:
            if speak and not cancel_ev.is_set():
                self.omni._enqueue_tts(cl, tag, priority="normal")

        try:
            res = await self.llm.answer_multimodal_qa_stream(
                question,
                obs,
                extra_ctx=extra_ctx,
                images=images or None,
                on_clause=_on_clause if speak else None,
                cancel_event=cancel_ev,
            )
            if res.get("ok") and res.get("answer"):
                self.omni._append_dialogue("user", question, "VISION-ASK")
                self.omni._append_dialogue("rua", str(res["answer"]), tag, float(res.get("total_ms", 0.0)))
                self.memory.record_event("vision_vlm", f"多模态VLM({res.get('model')}): {str(res['answer'])[:60]}", self.env.sim_time)
            return res
        finally:
            if self.omni._vlm_cancel_event is cancel_ev:
                self.omni._vlm_cancel_event = None

    def build_state_frame(self) -> Dict[str, Any]:
        tts_out = self.omni.drain_tts_events()
        emb_obs = self.env.get_observation()
        emb_obs["dexhand"] = self.dexhand.get_state()
        emb_obs["desktop_robot"] = self.desktop_robot.get_state()
        emb_obs["quadruped"] = self.quadruped.get_state()
        emb_obs["environment"] = self.terrain.snapshot()
        return {
            "type": "state",
            "server_time": round(time.time(), 3),
            "control_hz": round(self._actual_hz, 1),
            "active_demo": self._active_demo,
            "embodiment": emb_obs,
            "jepa": self.jepa.metrics.to_dict(),
            "agent": self.agent.snapshot(),
            "omni": self.omni.snapshot(),
            "memory": self.memory.snapshot(),
            "models": self.models.snapshot(),
            "llm": self.llm.snapshot(),
            "hardware": {
                "robot": self.hardware.snapshot(),
                "cameras": self.cameras.snapshot(),
                "dexhand": self.dexhand.snapshot(),
                "desktop_robot": self.desktop_robot.snapshot(),
                "quadruped": self.quadruped.snapshot(),
            },
            "audio_out": tts_out,
        }

    async def start(self, preload_models: bool = True) -> None:
        if self._running:
            return
        if preload_models:
            self.models.start_background_preload(
                preload_grounding=True,
                preload_whisper=True,
                preload_earlybird=True,
            )
        self._running = True
        self._loop_task = asyncio.create_task(self._control_loop())

    async def stop(self) -> None:
        self._running = False
        self.cameras.close()
        self.hardware.disconnect()
        self.dexhand.disconnect()
        self.desktop_robot.disconnect()
        self.quadruped.disconnect()
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
        if self._loop_task and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass

    async def _control_loop(self) -> None:
        while self._running:
            t0 = time.perf_counter()
            hz = max(10, min(60, int(self.cfg.server.control_hz)))
            dt = 1.0 / hz

            self.step_once(dt)

            now = time.perf_counter()
            if now - self._last_hz_ts >= 1.0:
                self._actual_hz = (self._tick_count - self._last_hz_ticks) / (now - self._last_hz_ts)
                self._last_hz_ts = now
                self._last_hz_ticks = self._tick_count

            if self._subscribers:
                frame = self.build_state_frame()
                dead = []
                for cb in list(self._subscribers):
                    try:
                        await cb(frame)
                    except Exception:
                        dead.append(cb)
                for cb in dead:
                    self._subscribers.discard(cb)

            elapsed = time.perf_counter() - t0
            await asyncio.sleep(max(0.004, dt - elapsed))

    # ------------------------------------------------------------------
    # One-Click Interactive Demo Scenarios
    # ------------------------------------------------------------------

    async def start_demo(self, scenario_id: str) -> Dict[str, Any]:
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
        self.reset_all()
        self._active_demo = scenario_id
        self._demo_task = asyncio.create_task(self._run_demo_script(scenario_id))
        return {"ok": True, "demo": scenario_id}

    async def _stream_simulated_speech(self, chunks: List[str], final_text: str, delay: float = 0.28) -> None:
        self.omni.on_vad_start()
        acc = ""
        for ch in chunks:
            acc += ch
            self.omni.on_partial_transcript(acc)
            await asyncio.sleep(delay)
        await self.omni.on_final_transcript(final_text, source="demo_voice")

    async def _run_demo_script(self, scenario_id: str) -> None:
        try:
            if scenario_id == "sort_multi_step":
                # Demonstrates Act-Before-Finish streaming pre-attention + Multi-step Slow Planning
                await self._stream_simulated_speech(
                    ["先把", "红色马克杯", "放到B区杯垫，", "再把蓝色方块放到A区托盘"],
                    "先把红色马克杯放到B区杯垫，再把蓝色方块放到A区托盘",
                    delay=0.32,
                )

            elif scenario_id == "barge_in_redirect":
                # Demonstrates mid-motion voice barge-in & seamless safe redirect
                await self.omni.on_final_transcript("把红色马克杯放到B区杯垫", source="demo_voice")
                await asyncio.sleep(2.1)
                await self._stream_simulated_speech(
                    ["等等！", "别拿红杯子，", "改把绿色饮料瓶放到C区回收盒"],
                    "等等！别拿红杯子，改把绿色饮料瓶放到C区回收盒",
                    delay=0.25,
                )

            elif scenario_id == "mid_task_qa":
                # Demonstrates concurrent Read-Only Q&A while robot keeps moving!
                await self.omni.on_final_transcript("把红色马克杯放到B区杯垫，再把蓝色方块放到A区托盘", source="demo_voice")
                await asyncio.sleep(2.6)
                await self.omni.on_final_transcript("你现在抓的是什么？JEPA评分多少？", source="demo_voice")
                await asyncio.sleep(2.5)
                await self.omni.on_final_transcript("红色杯子刚才在哪？", source="demo_voice")

            elif scenario_id == "jepa_disturbance":
                # Demonstrates JEPA Latent Surprise Spike + Dynamic Obstacle CEM MPC Avoidance + Slow Replan
                await self.omni.on_final_transcript("把红色马克杯放到A区托盘", source="demo_voice")
                await asyncio.sleep(1.3)
                # Shift target object & drop oscillating obstacle right in the middle of the path!
                self.inject_disturbance("move_object", {"obj_id": "red_mug", "x": -0.32, "y": 0.21})
                await asyncio.sleep(0.5)
                self.inject_disturbance("spawn_obstacle", {"active": True, "x": 0.04, "y": 0.14, "z": 0.19, "oscillate": True})

            elif scenario_id == "pour_and_estop":
                # Demonstrates Pouring skill + instant Voice E-Stop (safe hold!) + Resume
                await self.omni.on_final_transcript("把绿色饮料瓶倒进黄色玻璃杯", source="demo_voice")
                await asyncio.sleep(3.4)
                await self._stream_simulated_speech(["急停！", "别动！"], "急停！别动！", delay=0.18)
                await asyncio.sleep(2.3)
                await self.omni.on_final_transcript("继续", source="demo_voice")

        except asyncio.CancelledError:
            pass
        finally:
            self._active_demo = ""

    def get_skills_schema(self) -> List[Dict[str, Any]]:
        return SKILLS_SCHEMA
