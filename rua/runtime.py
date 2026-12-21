"""Real-time async RUA runtime orchestrator & interactive demo scenario runner."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional

from .agent import SKILLS_SCHEMA, DualSpeedAgent
from .config import RUAConfig, load_config
from .control_timing import ControlTiming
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
from .real_robots import FrankaUDPBridgeAdapter, HardwareRobotManager
from .vision_sync import VisionSync
from .terrains import TerrainEnvironmentManager


Frame = Dict[str, Any]
Subscriber = Callable[[Frame], Coroutine[Any, Any, None]]


class _StateStream:
    """One in-flight send and one replaceable state per subscriber."""

    def __init__(self) -> None:
        self.pending: Optional[Frame] = None
        self.task: Optional[asyncio.Task[None]] = None

    def offer(self, frame: Frame) -> None:
        # State is replaceable. Speech chunks and interrupts are one-shot events.
        if self.pending is not None:
            old = self.pending["audio_out"]
            new = frame["audio_out"]
            if not new["cancel_tts"] and (old["cancel_tts"] or old["tts_items"]):
                audio = {
                    **new,
                    "cancel_tts": old["cancel_tts"],
                    "cancel_gen_id": old["cancel_gen_id"],
                    "tts_items": old["tts_items"] + new["tts_items"],
                }
                frame = {**frame, "audio_out": audio}
        self.pending = frame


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
        self._connecting_arm: Optional[asyncio.Lock] = None
        self.agent.on_arm_stop = self._stop_arm
        self.agent.hardware_fault = lambda: self.hardware.fault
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
        self._subscribers: Dict[Subscriber, _StateStream] = {}
        self.timing = ControlTiming(max(10, min(60, int(self.cfg.server.control_hz))))
        self._tick_count: int = 0
        self._actual_hz: float = float(self.cfg.server.control_hz)
        self._last_hz_ts: float = time.perf_counter()
        self._last_hz_ticks: int = 0

        # Record initial baseline frame
        init_obs = self.env.get_observation()
        self.jepa.observe_and_learn(init_obs)
        self.memory.record_observation(init_obs, self.jepa.metrics.to_dict(), "", force=True)
        self.memory.record_event("system", "Kinesis 四层具身引擎初始化完成（Franka 7-DOF + DINOv2/JEPA + Omni 全双工）", 0.0)

    def subscribe(self, cb: Subscriber) -> None:
        self._subscribers.setdefault(cb, _StateStream())

    def unsubscribe(self, cb: Subscriber) -> None:
        stream = self._subscribers.pop(cb, None)
        if stream and stream.task and stream.task is not asyncio.current_task():
            stream.task.cancel()

    def _publish(self, frame: Frame) -> None:
        for cb, stream in self._subscribers.items():
            stream.offer(frame)
            if stream.task is None or stream.task.done():
                stream.task = asyncio.create_task(self._deliver(cb, stream))

    async def _deliver(self, cb: Subscriber, stream: _StateStream) -> None:
        try:
            while stream.pending is not None and self._subscribers.get(cb) is stream:
                frame, stream.pending = stream.pending, None
                await cb(frame)
        except Exception:
            logging.getLogger(__name__).exception("Removing failed state subscriber")
            if self._subscribers.get(cb) is stream:
                self.unsubscribe(cb)

    def reset_all(self) -> Dict[str, Any]:
        if self._demo_task and not self._demo_task.done():
            self._demo_task.cancel()
        self._active_demo = ""
        self.reset_vision_sync()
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
        if self.hardware.fault or self.agent.awaiting_arm_resume:
            self._hold_on_fault()
        init_obs = self._arm_observation()
        self.jepa.observe_and_learn(init_obs)
        self.memory.record_observation(init_obs, self.jepa.metrics.to_dict(), "", force=True)
        self.memory.record_event("system", "工作空间与 JEPA 世界模型已重置", 0.0)
        return self.build_state_frame()

    def set_environment(self, env_id: str) -> Dict[str, Any]:
        """Switch active multi-terrain simulation environment and adapt all mobile embodiments."""
        res = self.terrain.set_environment(env_id)
        if res.get("ok"):
            self.reset_vision_sync()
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

    async def connect_arm(self, driver_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Swap drivers between ticks. A pending handshake must never inherit motion."""
        if self._connecting_arm is None:
            self._connecting_arm = asyncio.Lock()
        async with self._connecting_arm:
            self.reset_vision_sync()
            current = self.hardware
            if current.driver or self.agent.active_task or self.agent.nudge_target is not None:
                self.agent.suspend_active("切换机械臂", estop=True)
            current.disconnect()
            if driver_id == "sim_franka":
                self.agent.awaiting_arm_resume = False
                return current.connect(driver_id, params)
            current.trip("connecting")
            self._hold_on_fault()
            candidate = HardwareRobotManager()
            candidate.safety.max_speed_mps = current.safety.max_speed_mps
            result = await asyncio.to_thread(candidate.connect, driver_id, params)
            if not self._running:
                candidate.disconnect()
                return {"ok": False, "error": "Runtime stopped"}
            if result.get("ok"):
                self.hardware = candidate
                self.agent.awaiting_arm_resume = True
                # Require explicit resume after switching to a hardware controller.
                self.env.emergency_stop(keep_grip=True)
            else:
                current.fault = result.get("error") or "connection_failed"
            return result

    def reset_vision_sync(self) -> None:
        self.models.vision_sync = VisionSync()

    def _stop_arm(self) -> None:
        self.reset_vision_sync()
        if self.hardware.driver is not None and not self.agent.awaiting_arm_resume:
            self.hardware.trip("operator_stop")

    def _hold_on_fault(self) -> None:
        if not self.env.estop_active or self.agent.active_task is not None:
            self.agent.suspend_active("硬件保护：" + self.hardware.fault, estop=True)

    def _arm_observation(self) -> Dict[str, Any]:
        return self.hardware.estimate(self.env.get_observation())

    def step_once(self, dt: float = 0.04) -> Dict[str, Any]:
        """Advance the complete 4-layer RUA closed loop by one control step."""
        driver = self.hardware.driver
        priming = False
        if self.hardware.check_link() or self.agent.awaiting_arm_resume:
            self._hold_on_fault()
        # Establish a matched state before allowing motion from a table-frame bridge.
        elif (isinstance(driver, FrankaUDPBridgeAdapter) and driver.table_frame
              and driver.commands_sent == 0 and not self.env.estop_active):
            priming = True
            initial = driver.last_telemetry
            command_at = time.monotonic()
            self.hardware.dispatch_step(ActionCommand(source="feedback_probe"), initial["q"], initial["gripper"], dt)
            if self.hardware.fault:
                self._hold_on_fault()
        obs = self._arm_observation()
        arm = obs["robot"]
        if arm["state_source"] == "franka_feedback" and not self.env.estop_active:
            # Align the twin before the next IK solve and agent phase checks.
            self.env.ee_pos = list(arm["ee_pos"])
            self.env.ee_vel = list(arm["ee_vel"])
            self.env.gripper = arm["gripper"]
        self.jepa.world_hint = (self.models.vision_sync.hint
                                if driver is None and self.cfg.jepa.visual_mpc_weight > 0 else None)
        cmd = ActionCommand() if priming else self.agent.tick(obs, dt)
        if not priming:
            command_at = time.monotonic()
        next_obs = self.env.step(cmd, dt)
        self._last_cmd_vec = [cmd.dx, cmd.dy, cmd.dz, cmd.gripper_cmd]

        # Mirror safe clamped commands to real physical robot driver when connected!
        if self.env.estop_active:
            if driver is not None and driver.commands_sent and not self.hardware.fault:
                self.hardware.trip("operator_stop")
        elif not priming and driver is not None and driver is self.hardware.driver:
            command_at = time.monotonic()
            self.hardware.dispatch_step(cmd, self.env.joint_angles, self.env.gripper, dt)
        if self.hardware.fault:
            self._hold_on_fault()
            next_obs = self.env.get_observation()
        next_obs = self.hardware.estimate(next_obs)
        self._record_vision_state(next_obs["robot"], cmd, dt, driver, command_at)

        # Advance multi-embodiment channels: Dexterous Hand + Desktop Robot (NVIDIA Microduck)
        held_obj = None
        if self.env.held_object_id and self.env.held_object_id in self.env.objects:
            held_obj = self.env.objects[self.env.held_object_id].to_dict()
        self.dexhand.step(dt, arm_gripper=next_obs["robot"]["gripper"], held_object=held_obj, arm_estop=self.env.estop_active)
        self.desktop_robot.step(
            dt,
            scene_objects=self.env.objects,
            arm_ee_pos=next_obs["robot"]["ee_pos"],
            arm_estop=self.env.estop_active,
        )
        self.quadruped.step(dt, arm_estop=self.env.estop_active)

        if not self.hardware.fault:
            self.jepa.observe_and_learn(next_obs, self._last_cmd_vec)
        self.memory.record_observation(
            next_obs,
            self.jepa.metrics.to_dict(),
            self.agent.active_task_description(),
        )
        self.omni.flush_agent_voice_events()
        self._tick_count += 1
        return next_obs

    def _record_vision_state(self, arm, cmd, dt, driver, command_at):
        sync = self.models.vision_sync
        source = arm["state_source"]
        if arm["estop"] or source not in ("simulation", "franka_feedback"):
            if sync.history:
                self.reset_vision_sync()
            return
        at = time.monotonic()
        if source == "franka_feedback":
            at = driver.feedback_at
            cmd = driver.clamp_action(cmd, dt)
        if sync.history and (sync.history[-1].source != source or
                             not 0 < at - sync.history[-1].at <= sync.MAX_GAP):
            self.reset_vision_sync()
            sync = self.models.vision_sync
        rotation = (self.env.kin.forward_kinematics(arm["joint_angles"])["tcp_rot"]
                    if source == "franka_feedback" else self.env.tcp_rotation)
        sync.mpc_dt = dt if source == "simulation" and self.cfg.jepa.visual_mpc_weight > 0 else None
        sync.record(self._tick_count + 1, at, arm, rotation, cmd, command_at)

    async def process_vision_frame_async(self, cam_id: str, b64_jpeg: str, *,
                                         control_seq=None, batch=None, stream=None,
                                         received_at=None) -> Optional[Dict[str, Any]]:
        """Resolve the capture against control history before scheduling inference."""
        at = time.monotonic() if received_at is None else received_at
        slot_mode = self.cameras.slots.get(cam_id, {}).get("mode", "sim_webgl")
        if slot_mode in ("opencv", "realsense"):
            raw, at = self.cameras.timed_frame(cam_id)
            clock = "camera_read"
        else:
            raw = self.cameras.ingest_jpeg_b64(cam_id, b64_jpeg)
            clock = "receive"
        if raw is None or self._vision_busy.get(cam_id, False):
            return None
        if self.models.models_status["dinov2_jepa"]["status"] != "ready":
            return None
        sync = self.models.vision_sync
        seq = control_seq if slot_mode == "sim_webgl" else None
        if seq is not None:
            clock = "rendered_control"
        capture = sync.capture(at, clock, seq, batch, stream)
        self._vision_busy[cam_id] = True
        try:
            res = await asyncio.to_thread(self.models.encode_vision_jepa, cam_id, raw,
                                          self._last_cmd_vec, sync, capture)
            if sync is not self.models.vision_sync:
                return None
            # Multi-step error accumulates. The existing trigger is one-step only.
            if (res and res.get("jepa_paired") and res["sync"]["steps"] == 1
                    and res["sync"]["source"] == "franka_feedback"
                    and time.monotonic() - capture.sample.at <= sync.MAX_GAP and
                    all(self.cameras.slots[k]["mode"] != "sim_webgl" for k in ("exo", "wrist"))):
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

    def build_state_frame(self, *, broadcast: bool = False) -> Dict[str, Any]:
        # HTTP reads and new-client snapshots must not consume broadcast events.
        tts_out = self.omni.drain_tts_events() if broadcast else {
            "cancel_tts": False, "cancel_gen_id": 0,
            "active_gen_id": self.omni.tts_generation_id, "tts_items": [],
        }
        emb_obs = self._arm_observation()
        emb_obs["dexhand"] = self.dexhand.get_state()
        emb_obs["desktop_robot"] = self.desktop_robot.get_state()
        emb_obs["quadruped"] = self.quadruped.get_state()
        emb_obs["environment"] = self.terrain.snapshot()
        return {
            "type": "state",
            "server_time": round(time.time(), 3),
            "control_seq": self._tick_count,
            "control_hz": round(self._actual_hz, 1),
            "control_timing": self.timing.snapshot(),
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
        self._last_hz_ts = time.perf_counter()
        self._last_hz_ticks = self._tick_count
        self.timing = ControlTiming(max(10, min(60, int(self.cfg.server.control_hz))))
        self._running = True
        self._loop_task = asyncio.create_task(self._control_loop())

    async def stop(self) -> None:
        self._running = False
        self.reset_vision_sync()
        sends = [stream.task for stream in self._subscribers.values() if stream.task]
        for cb in list(self._subscribers):
            self.unsubscribe(cb)
        if sends:
            await asyncio.gather(*sends, return_exceptions=True)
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
            self.timing.begin(t0, hz)

            self.step_once(dt)

            now = time.perf_counter()
            if now - self._last_hz_ts >= 1.0:
                self._actual_hz = (self._tick_count - self._last_hz_ticks) / (now - self._last_hz_ts)
                self._last_hz_ts = now
                self._last_hz_ticks = self._tick_count

            if self._subscribers:
                self._publish(self.build_state_frame(broadcast=True))

            elapsed = time.perf_counter() - t0
            self.timing.finish(elapsed)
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
