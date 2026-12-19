"""Omni Full-Duplex Interaction Engine for Kinesis (Streaming Voice, Barge-in & Concurrent QA).

Coordinates simultaneous audio/text streaming ingestion, Voice Activity Detection (VAD),
Act-Before-Finish partial triggers, <30ms Barge-in cancellation, Mid-Task Read-Only Q&A
without losing active motor execution, and streaming TTS output state.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any, Deque, Dict, List

from .agent import DualSpeedAgent
from .config import OmniConfig
from .embodiment import SimTabletopAdapter
from .jepa import ActionConditionedJEPA
from .memory import EmbodiedMemory


STOP_KEYWORDS = [
    "停", "停下", "停止", "急停", "别动", "別動", "等等", "先停", "暂停", "暫停",
    "stop", "halt", "freeze", "wait", "pause", "estop",
]

RESUME_KEYWORDS = [
    "继续", "恢复", "接着做", "继续做", "resume", "continue", "go on",
]

QA_MARKERS = [
    "?", "？", "什么", "在哪", "哪里", "多少", "几个", "哪些", "刚才", "之前",
    "历史", "记忆", "惊奇", "碰撞", "评分", "状态", "为什么", "有没有", "电量", "握力", "姿态",
    "what", "where", "how", "which", "status", "memory", "history", "surprise", "score", "battery", "force",
]

NUDGE_MARKERS = [
    "往左", "往右", "抬高", "降低", "往上", "往下", "往前", "往后", "松开", "放开",
    "move left", "move right", "move up", "move down", "release", "open gripper",
]

DESKTOP_ROBOT_MARKERS = [
    "小黄鸭", "microduck", "micro duck", "duck", "鸭子", "桌面机器人", "reachy", "open duck",
]

DEXHAND_MARKERS = [
    "灵巧手", "五指", "手势", "dexhand", "dexterous hand", "inspire", "leap hand",
    "比耶", "ok手势", "比个ok", "握拳", "包络抓", "三指", "捏取", "平行夹爪",
    "hand wave", "hand pinch", "hand open", "hand point", "hand ok", "hand peace",
    "hand fist", "hand grasp", "power grasp", "tripod grasp",
]

QUADRUPED_MARKERS = [
    "宇树", "机器狗", "机械狗", "四足", "go2", "unitree", "b2", "quadruped", "robot dog",
]

ENVIRONMENT_SWITCH_VERBS = ["切换", "切到", "换到", "进入", "打开", "switch to", "change terrain", "load terrain", "load environment"]
ENVIRONMENT_KEYWORDS = [
    "地形", "环境", "台阶", "斜坡", "碎石", "沙地", "崎岖", "仓储", "仓库", "车间",
    "草坪", "公园", "厨房", "客厅", "实验台", "stairs", "ramp", "rough", "rocks",
    "warehouse", "park", "grass", "lawn", "kitchen", "optical lab",
]

ARM_MANIP_VERBS = [
    "放到", "放进", "搬到", "移到", "改放", "改拿", "改把", "别拿", "换成",
    "堆叠", "叠到", "倒进", "倒入", "整理桌面", "分类整理", "抓起", "拿起",
    "put ", "place ", "move the", "stack ", "pour ", "sort ", "pick ",
]
COMPOUND_CONNECTORS = ["然后", "再把", "再让", "同时", "顺便", "并且", "并让", "一边", "and then", "while", "also", ";", "；"]


class OmniDuplexEngine:
    """Full-duplex multimodal turn-taking & intent router."""

    def __init__(
        self,
        cfg: OmniConfig,
        env: SimTabletopAdapter,
        jepa: ActionConditionedJEPA,
        agent: DualSpeedAgent,
        memory: EmbodiedMemory,
        dexhand: Any = None,
        desktop_robot: Any = None,
        quadruped: Any = None,
        terrain: Any = None,
        on_env_change: Any = None,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.jepa = jepa
        self.agent = agent
        self.memory = memory
        self.dexhand = dexhand
        self.desktop_robot = desktop_robot
        self.quadruped = quadruped
        self.terrain = terrain
        self.on_env_change = on_env_change

        self.duplex_state: str = "IDLE"
        self.mic_active: bool = False
        self.vad_speaking: bool = False
        self.tts_speaking: bool = False
        self.tts_generation_id: int = 0
        self.partial_transcript: str = ""
        self.last_intent: str = "NONE"
        self.last_latency_ms: float = 0.0
        self.barge_in_count: int = 0
        self.concurrent_qa_count: int = 0

        self.dialogue: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._tts_queue: List[Dict[str, Any]] = []
        self._tts_cancel_flag: bool = False
        self._partial_stop_latched: bool = False

    def reset(self) -> None:
        self.duplex_state = "IDLE"
        self.vad_speaking = False
        self.tts_speaking = False
        self.partial_transcript = ""
        self.last_intent = "NONE"
        self.barge_in_count = 0
        self.concurrent_qa_count = 0
        self.dialogue.clear()
        self._tts_queue.clear()
        self._partial_stop_latched = False

    def _append_dialogue(self, role: str, text: str, tag: str, latency_ms: float = 0.0) -> Dict[str, Any]:
        entry = {
            "id": int(time.time() * 1000) % 10_000_000 + len(self.dialogue),
            "ts": round(time.time(), 2),
            "sim_time": round(self.env.sim_time, 2),
            "role": role,  # "user" | "rua" | "system"
            "text": text,
            "tag": tag,
            "latency_ms": round(latency_ms, 1),
        }
        self.dialogue.append(entry)
        return entry

    def _enqueue_tts(self, text: str, tag: str = "RUA", priority: str = "normal") -> None:
        self.tts_generation_id += 1
        if self.cfg.tts_enabled:
            self.tts_speaking = True
        self._tts_queue.append(
            {
                "gen_id": self.tts_generation_id,
                "text": text,
                "tag": tag,
                "priority": priority,
                "speak": self.cfg.tts_enabled,
            }
        )

    def drain_tts_events(self) -> Dict[str, Any]:
        """Collect pending TTS speech items and barge-in cancel signals for WebSocket broadcast."""
        items = list(self._tts_queue)
        self._tts_queue.clear()
        cancel = self._tts_cancel_flag
        self._tts_cancel_flag = False
        return {"cancel_tts": cancel, "tts_items": items}

    def update_state_machine(self) -> str:
        """Compute live full-duplex state badge from concurrent mic/tts/motor flags."""
        acting = self.agent.is_busy()
        if self.env.estop_active:
            self.duplex_state = "SAFETY_HALT"
        elif self.vad_speaking and acting:
            self.duplex_state = "FULL_DUPLEX_LISTEN_ACT"
        elif self.tts_speaking and acting:
            self.duplex_state = "ACTING_AND_SPEAKING"
        elif self.vad_speaking:
            self.duplex_state = "LISTENING"
        elif acting:
            self.duplex_state = "ACTING"
        elif self.tts_speaking:
            self.duplex_state = "SPEAKING"
        elif self.agent.has_suspended():
            self.duplex_state = "BARGE_IN_HOLD"
        else:
            self.duplex_state = "IDLE"
        return self.duplex_state

    def on_vad_start(self) -> Dict[str, Any]:
        """User began speaking: instantly cancel ongoing robot TTS (full-duplex barge-in)."""
        self.vad_speaking = True
        self._partial_stop_latched = False
        if self.cfg.barge_in_enabled and self.tts_speaking:
            self.tts_speaking = False
            self._tts_cancel_flag = True
        self.update_state_machine()
        return {"duplex_state": self.duplex_state, "tts_cancelled": self._tts_cancel_flag}

    def on_vad_end(self) -> None:
        self.vad_speaking = False
        self.partial_transcript = ""
        self._partial_stop_latched = False
        self.update_state_machine()

    def on_tts_finished(self) -> None:
        self.tts_speaking = False
        self.update_state_machine()

    def on_partial_transcript(self, partial_text: str) -> Dict[str, Any]:
        """Act-Before-Finish: react to streaming partial utterances in <20ms."""
        t0 = time.perf_counter()
        self.partial_transcript = partial_text.strip()
        self.vad_speaking = bool(self.partial_transcript)
        low = self.partial_transcript.lower()
        triggered = None

        if not self.partial_transcript:
            self.update_state_machine()
            return {"triggered": None}

        # 1. Immediate stop-word reflex before sentence finishes!
        if self.cfg.barge_in_enabled and not self._partial_stop_latched:
            if any(kw in low for kw in ["急停", "停下", "别动", "等等", "stop", "halt", "freeze"]):
                self._partial_stop_latched = True
                self.barge_in_count += 1
                self._tts_cancel_flag = True
                self.tts_speaking = False
                self.agent.suspend_active(f"流式半句急停触发：「{self.partial_transcript}」", estop=True)
                if self.dexhand is not None:
                    self.dexhand.emergency_stop(keep_grip=True)
                if self.desktop_robot is not None:
                    self.desktop_robot.emergency_stop()
                if self.quadruped is not None:
                    self.quadruped.emergency_stop()
                ms = (time.perf_counter() - t0) * 1000.0
                self.last_latency_ms = ms
                self.last_intent = "PARTIAL_HARD_STOP"
                triggered = "PARTIAL_HARD_STOP"
                self._append_dialogue("system", f"⚡ 流式半句急停命中（{ms:.1f}ms）：「{self.partial_transcript}」", "BARGE-IN", ms)
                self.update_state_machine()
                return {"triggered": triggered, "latency_ms": ms}

        # 2. Early visual pre-attention & JEPA latent pre-warming ("Act-Before-Finish")
        if self.cfg.act_before_finish and not self.agent.is_busy():
            attended = self.agent.fast_pre_attend(self.partial_transcript)
            if attended:
                triggered = f"PRE_ATTEND:{attended}"

        self.update_state_machine()
        return {"triggered": triggered, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def _classify_intent(self, text: str) -> str:
        low = text.lower().strip()

        # Check resume first
        if any(k == low or (k in low and len(low) <= 14) for k in RESUME_KEYWORDS):
            return "RESUME"

        # Check multi-embodiment direct queries vs single-device commands vs compound missions
        is_qa = any(m in low for m in QA_MARKERS)
        has_quad_ref = any(m in low for m in QUADRUPED_MARKERS)
        has_desktop_ref = any(m in low for m in DESKTOP_ROBOT_MARKERS)
        has_dexhand_ref = any(m in low for m in DEXHAND_MARKERS)
        has_env_switch = any(v in low for v in ENVIRONMENT_SWITCH_VERBS) and any(k in low for k in ENVIRONMENT_KEYWORDS)
        has_arm_action = (
            any(v in low for v in ARM_MANIP_VERBS)
            or (self.env.resolve_zone(low) is not None)
            or (("把" in low) and any(v in low for v in ["抓", "拿", "放", "叠", "倒", "捏"]))
        )
        has_compound = any(c in low for c in COMPOUND_CONNECTORS)
        secondary_hits = int(has_env_switch) + int(has_quad_ref) + int(has_desktop_ref) + int(has_dexhand_ref)

        # Single-channel fast path ONLY when exclusively one secondary device/terrain is addressed
        if secondary_hits == 1 and not has_arm_action and not has_compound and not is_qa:
            if has_env_switch:
                return "ENVIRONMENT_SWITCH"
            if has_quad_ref:
                return "QUADRUPED_CMD"
            if has_desktop_ref:
                return "DESKTOP_ROBOT_CMD"
            if has_dexhand_ref:
                return "DEXHAND_CMD"

        # Compound / cross-embodiment mission -> route directly into unified DualSpeedAgent planner!
        if (secondary_hits >= 2 or (secondary_hits >= 1 and has_arm_action)) and not is_qa:
            return "REDIRECT" if self.agent.is_busy() else "NEW_TASK"

        # Check pure stop/pause (without a redirect target object/zone)
        has_stop = any(k in low for k in STOP_KEYWORDS)
        has_target = (self.env.resolve_object(low) is not None) or (self.env.resolve_zone(low) is not None)
        if has_stop and not has_target:
            return "HARD_STOP"

        # Check concurrent Read-Only Q&A (must NOT disturb active task!)
        is_imperative = any(
            v in low
            for v in [
                "放到", "放进", "改放", "改拿", "改把", "别拿", "换成",
                "堆叠", "叠到", "倒进", "倒入", "整理桌面", "分类整理",
                "put ", "place ", "move the", "stack ", "pour ", "sort ",
            ]
        ) or (("把" in low) and any(v in low for v in ["抓", "拿", "放", "叠", "倒"]))
        if is_qa and not is_imperative:
            return "READ_ONLY_QA"

        # Check Fast-Loop direct nudge
        if any(m in low for m in NUDGE_MARKERS) and not is_imperative:
            return "DIRECT_NUDGE"

        # If robot is already busy (or paused from partial stop), new command is a REDIRECT / BARGE-IN
        if self.agent.is_busy() or has_stop:
            return "REDIRECT"

        return "NEW_TASK"

    async def on_final_transcript(self, text: str, source: str = "voice") -> Dict[str, Any]:
        """Process finalized utterance through the Full-Duplex Intent Arbiter."""
        t0 = time.perf_counter()
        cleaned = text.strip()
        was_partial_stop = self._partial_stop_latched
        self.partial_transcript = ""
        self.vad_speaking = False
        self._partial_stop_latched = False
        if not cleaned:
            return {"ok": False, "intent": "EMPTY"}

        intent = self._classify_intent(cleaned)
        self.last_intent = intent

        self._append_dialogue("user", cleaned, f"{source.upper()}·{intent}")
        self.memory.record_event("speech", f"用户({intent})：{cleaned}", self.env.sim_time)

        # Cancel any stale robot speech on user turn
        if self.cfg.barge_in_enabled and self.tts_speaking:
            self._tts_cancel_flag = True

        # 1. HARD STOP (synchronized across Arm + Dexterous Hand + Desktop Robot)
        if intent == "HARD_STOP":
            if not was_partial_stop:
                self.barge_in_count += 1
                self.agent.suspend_active(f"语音安全急停：{cleaned}", estop=True)
            if self.dexhand is not None:
                self.dexhand.emergency_stop(keep_grip=True)
            if self.desktop_robot is not None:
                self.desktop_robot.emergency_stop()
            if self.quadruped is not None:
                self.quadruped.emergency_stop()
            held = self.env.held_object_id
            hold_note = f"（安全握持「{self.env.objects[held].name_zh}」防跌落）" if held else ""
            reply = f"已立即联动全设备安全急停{hold_note}，说「继续」即可断点恢复。"
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "FAST·ESTOP", ms)
            self._enqueue_tts(reply, "ESTOP", priority="high")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "latency_ms": ms, "already_halted": was_partial_stop}

        # 1A. ENVIRONMENT / TERRAIN SWITCH — instant world switch!
        if intent == "ENVIRONMENT_SWITCH" and self.on_env_change is not None:
            reply, res = self._dispatch_environment_nl(cleaned)
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "TERRAIN", ms)
            self._enqueue_tts(reply, "TERRAIN")
            self.update_state_machine()
            return {"ok": res.get("ok", False), "intent": intent, "reply": reply, "environment": res, "latency_ms": ms}

        # 1B-0. UNITREE QUADRUPED (Go2 / B2) — runs concurrently without halting Arm!
        if intent == "QUADRUPED_CMD" and self.quadruped is not None:
            reply, res = self._dispatch_quadruped_nl(cleaned)
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "UNITREE-GO2", ms)
            self.memory.record_event("quadruped", f"宇树机器狗指令：{reply}", self.env.sim_time)
            self._enqueue_tts(reply, "UNITREE-GO2")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "quadruped": res, "latency_ms": ms}

        # 1B. DESKTOP ROBOT (NVIDIA Microduck / Reachy Mini) — runs concurrently without halting Arm!
        if intent == "DESKTOP_ROBOT_CMD" and self.desktop_robot is not None:
            reply, res = self._dispatch_desktop_robot_nl(cleaned)
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "MICRODUCK", ms)
            self.memory.record_event("desktop_robot", f"桌面机器人指令：{reply}", self.env.sim_time)
            self._enqueue_tts(reply, "MICRODUCK")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "desktop_robot": res, "latency_ms": ms}

        # 1C. DEXTEROUS HAND (Inspire RH56 / LEAP / Dex3 / Sim) — runs concurrently!
        if intent == "DEXHAND_CMD" and self.dexhand is not None:
            reply, res = self._dispatch_dexhand_nl(cleaned)
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "DEXHAND", ms)
            self.memory.record_event("dexhand", f"灵巧手指令：{reply}", self.env.sim_time)
            self._enqueue_tts(reply, "DEXHAND")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "dexhand": res, "latency_ms": ms}

        # 2. RESUME
        if intent == "RESUME":
            resumed, reply = self.agent.resume_suspended()
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "RESUME", ms)
            self._enqueue_tts(reply, "RESUME")
            self.update_state_machine()
            return {"ok": resumed, "intent": intent, "reply": reply, "latency_ms": ms}

        # 3. READ-ONLY Q&A (concurrent answer WITHOUT breaking active task!)
        if intent == "READ_ONLY_QA":
            self.concurrent_qa_count += 1
            low_q = cleaned.lower()
            if self.quadruped is not None and any(m in low_q for m in QUADRUPED_MARKERS):
                qs = self.quadruped.get_state()
                answer = (
                    f"宇树机器狗（{qs['model']}）当前处于「{qs['gait_mode']}」步态，"
                    f"电量 {qs['battery_pct']}% ({qs['voltage_v']}V)，"
                    f"4D 激光雷达前向测距 {qs['lidar_front_m']}m，IMU 姿态 Roll={qs['imu']['roll_deg']}° Pitch={qs['imu']['pitch_deg']}°。"
                )
            elif self.desktop_robot is not None and any(m in low_q for m in DESKTOP_ROBOT_MARKERS):
                ds = self.desktop_robot.get_state()
                answer = (
                    f"Microduck 小黄鸭当前处于「{ds['gait_state']} / {ds['emotion']}」状态，"
                    f"电量 {ds['battery_pct']}% ({ds['voltage_v']}V)，"
                    f"前向 ToF 测距 {ds['tof_front_m']}m，IMU 姿态 Roll={ds['imu']['roll_deg']}° Pitch={ds['imu']['pitch_deg']}°。"
                )
            elif self.dexhand is not None and any(m in low_q for m in DEXHAND_MARKERS):
                hs = self.dexhand.get_state()
                answer = (
                    f"灵巧手（{hs['driver']}）当前手势「{hs['gesture_zh']}」，"
                    f"总握力 {hs['total_force_n']}N（上限 {int(hs['force_limit'] * 100)}%），"
                    f"{'已挂载于机械臂法兰' if hs['mounted_on_arm'] else '待机未挂载'}。"
                )
            else:
                obs = self.env.get_observation()
                extra_ctx = {
                    "environment": self.terrain.snapshot() if self.terrain is not None else {},
                    "safety_gate": dict(self.agent.safety_gate_stats),
                }
                answer = self.memory.answer_query(
                    cleaned,
                    obs,
                    self.jepa.metrics.to_dict(),
                    self.agent.active_task_description(),
                    extra_ctx=extra_ctx,
                )
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            tag = "QA-CONCURRENT" if self.agent.is_busy() else "QA-MEMORY"
            if self.agent.is_busy():
                answer = f"[任务不停机并发回复] {answer}"
            self._append_dialogue("rua", answer, tag, ms)
            self.memory.record_event("qa", f"并发只读问答：{cleaned}", self.env.sim_time)
            self._enqueue_tts(answer.replace("[任务不停机并发回复] ", ""), tag)
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": answer, "latency_ms": ms}

        # 4. DIRECT FAST NUDGE
        if intent == "DIRECT_NUDGE":
            reply = self.agent.fast_direct_nudge(cleaned) or "已执行微调。"
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "FAST·NUDGE", ms)
            self._enqueue_tts(reply, "FAST")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "latency_ms": ms}

        # 5. REDIRECT (Barge-In Mid-Motion Replan) or NEW_TASK
        is_redirect = intent == "REDIRECT"
        if is_redirect:
            self.barge_in_count += 1
        plan_out = await self.agent.plan_and_dispatch(cleaned, is_redirect=is_redirect)
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_latency_ms = ms
        tag = "BARGE-IN·REPLAN" if is_redirect else f"SLOW·{plan_out.get('planner', 'HTN').upper()}"
        self._append_dialogue("rua", plan_out["reply"], tag, ms)
        self._enqueue_tts(plan_out["reply"], tag)
        self.update_state_machine()
        return {
            "ok": plan_out["ok"],
            "intent": intent,
            "reply": plan_out["reply"],
            "skills": plan_out.get("skills", []),
            "latency_ms": ms,
        }

    def _dispatch_environment_nl(self, text: str) -> tuple[str, Dict[str, Any]]:
        low = text.lower()
        target_env = "optical_lab"
        if any(k in low for k in ["台阶", "楼梯", "斜坡", "爬坡", "stairs", "ramp", "parkour"]):
            target_env = "outdoor_stairs_ramp"
        elif any(k in low for k in ["碎石", "沙地", "崎岖", "越野", "岩石", "rough", "rock", "gravel"]):
            target_env = "rough_rocks_gravel"
        elif any(k in low for k in ["仓储", "仓库", "工业", "车间", "物流", "warehouse", "industrial"]):
            target_env = "warehouse_logistics"
        elif any(k in low for k in ["厨房", "客厅", "居家", "实木", "kitchen", "home", "oak"]):
            target_env = "home_kitchen"
        elif any(k in low for k in ["草坪", "公园", "草地", "户外", "park", "grass", "lawn"]):
            target_env = "park_grass_lawn"
        res = self.on_env_change(target_env)
        if res.get("ok"):
            env_info = res["environment"]
            return f"已将工作台切换至「{env_info['name_zh']}」，全部具身模型已自动适配该地形高度场。", res
        return f"环境切换失败：{res.get('error', '')}", res

    def _dispatch_quadruped_nl(self, text: str) -> tuple[str, Dict[str, Any]]:
        low = text.lower()
        cmd: Dict[str, Any] = {}
        if any(k in low for k in ["停", "stop", "halt", "立正"]):
            cmd = {"action": "stop"}
        elif any(k in low for k in ["爬台阶", "爬楼梯", "上坡", "爬坡", "climb", "stairs"]):
            cmd = {"action": "climb_stairs"}
        elif any(k in low for k in ["巡逻", "巡检", "patrol", "inspect"]):
            cmd = {"action": "patrol"}
        elif any(k in low for k in ["小跑", "快跑", "trot", "run"]):
            cmd = {"action": "trot", "duration": 3.0}
        elif any(k in low for k in ["坐下", "坐", "sit"]):
            cmd = {"action": "sit"}
        elif any(k in low for k in ["趴下", "卧下", "躺下", "lie down", "stand down", "down", "crouch"]):
            cmd = {"action": "stand_down"}
        elif any(k in low for k in ["站起来", "起立", "站立", "stand up", "stand"]):
            cmd = {"action": "stand_up"}
        elif any(k in low for k in ["打招呼", "招手", "握手", "hello", "greet", "wave"]):
            cmd = {"action": "hello"}
        elif any(k in low for k in ["伸懒腰", "伸展", "stretch"]):
            cmd = {"action": "stretch"}
        elif any(k in low for k in ["跳", "跳跃", "jump"]):
            cmd = {"action": "jump"}
        elif any(k in low for k in ["扭腰", "摇尾巴", "跳舞", "wiggle", "dance"]):
            cmd = {"action": "wiggle"}
        elif any(k in low for k in ["后退", "往后", "back"]):
            cmd = {"action": "walk_backward", "duration": 2.2}
        elif any(k in low for k in ["左转", "往左", "turn left", "left"]):
            cmd = {"action": "turn_left", "duration": 1.6}
        elif any(k in low for k in ["右转", "往右", "turn right", "right"]):
            cmd = {"action": "turn_right", "duration": 1.6}
        elif any(k in low for k in ["回原点", "回去", "home"]):
            cmd = {"action": "home"}
        else:
            cmd = {"action": "walk_forward", "duration": 2.6}
        res = self.quadruped.apply_command(cmd)
        return res.get("note", "已向宇树 Go2 下发四足运动指令。"), res

    def _dispatch_desktop_robot_nl(self, text: str) -> tuple[str, Dict[str, Any]]:
        low = text.lower()
        cmd: Dict[str, Any] = {}
        if any(k in low for k in ["停", "stop", "halt", "立正", "stand"]):
            cmd = {"action": "stop"}
        elif any(k in low for k in ["看看", "看", "盯", "注视", "look at", "watch", "track"]):
            obj = self.env.resolve_object(low)
            target = obj.obj_id if obj is not None else ("arm_ee" if any(k in low for k in ["臂", "arm", "手", "gripper"]) else "red_mug")
            cmd = {"action": "look_at", "target": target}
        elif any(k in low for k in ["前", "走", "forward", "walk", "advance"]):
            if any(k in low for k in ["后", "退", "back"]):
                cmd = {"action": "walk_backward", "duration": 2.0}
            else:
                cmd = {"action": "walk_forward", "duration": 2.2}
        elif any(k in low for k in ["后退", "往后", "back"]):
            cmd = {"action": "walk_backward", "duration": 2.0}
        elif any(k in low for k in ["转圈", "转一圈", "spin", "circle"]):
            cmd = {"action": "spin"}
        elif any(k in low for k in ["左转", "往左", "turn left", "left"]):
            cmd = {"action": "turn_left", "duration": 1.4}
        elif any(k in low for k in ["右转", "往右", "turn right", "right"]):
            cmd = {"action": "turn_right", "duration": 1.4}
        elif any(k in low for k in ["打招呼", "问好", "你好", "hello", "greet", "hi", "招手"]):
            cmd = {"action": "greet"}
        elif any(k in low for k in ["跳舞", "摇摆", "开心", "高兴", "dance", "happy"]):
            cmd = {"action": "dance"}
        elif any(k in low for k in ["点头", "nod", "同意"]):
            cmd = {"action": "nod"}
        elif any(k in low for k in ["摇头", "shake"]):
            cmd = {"action": "shake_head"}
        elif any(k in low for k in ["嘎嘎", "张嘴", "叫", "quack", "beak"]):
            cmd = {"action": "quack"}
        elif any(k in low for k in ["蹲", "趴", "睡", "crouch", "sit", "sleep"]):
            cmd = {"action": "crouch"}
        elif any(k in low for k in ["歪头", "好奇", "卖萌", "curious"]):
            cmd = {"action": "curious"}
        elif any(k in low for k in ["回原点", "回去", "回家", "复位", "home", "reset"]):
            cmd = {"action": "home"}
        else:
            cmd = {"action": "greet"}

        res = self.desktop_robot.apply_command(
            cmd,
            scene_objects=self.env.objects,
            arm_ee_pos=self.env.ee_pos,
        )
        return str(res.get("note", "已执行小黄鸭桌面机器人指令。")), res

    def _dispatch_dexhand_nl(self, text: str) -> tuple[str, Dict[str, Any]]:
        low = text.lower()
        if any(k in low for k in ["平行夹爪", "换回夹爪", "卸载灵巧手", "parallel gripper"]):
            res = self.dexhand.apply_command({"mounted_on_arm": False})
            return "已切换回 Franka 标准平行夹爪模式。", res

        gesture = None
        if any(k in low for k in ["张开", "松开", "open", "release"]):
            gesture = "open"
        elif any(k in low for k in ["挥手", "招手", "wave", "hello"]):
            gesture = "wave"
        elif any(k in low for k in ["ok", "ＯＫ"]):
            gesture = "ok"
        elif any(k in low for k in ["比耶", "剪刀手", "peace", "victory"]):
            gesture = "peace"
        elif any(k in low for k in ["指向", "食指", "point"]):
            gesture = "point"
        elif any(k in low for k in ["三指", "tripod"]):
            gesture = "tripod"
        elif any(k in low for k in ["捏", "精密", "pinch"]):
            gesture = "pinch"
        elif any(k in low for k in ["握拳", "拳头", "fist"]):
            gesture = "fist"
        elif any(k in low for k in ["包络", "握紧", "抓紧", "power", "grasp"]):
            gesture = "power_grasp"

        if gesture:
            res = self.dexhand.apply_command({"mounted_on_arm": True, "gesture": gesture})
            return f"灵巧手已执行「{res.get('label_zh', gesture)}」手势。", res

        res = self.dexhand.apply_command({"mounted_on_arm": True})
        return "已挂载并激活 5 指灵巧手模式（与机械臂抓取自动协同）。", res

    def flush_agent_voice_events(self) -> None:
        """Pull autonomous Slow-Loop / JEPA-Reflex status announcements into Omni TTS."""
        for evt in self.agent.pop_voice_events():
            self._append_dialogue("rua", evt["text"], evt["tag"])
            self._enqueue_tts(evt["text"], evt["tag"])

    def snapshot(self) -> Dict[str, Any]:
        return {
            "duplex_state": self.update_state_machine(),
            "full_duplex": self.cfg.full_duplex,
            "act_before_finish": self.cfg.act_before_finish,
            "barge_in_enabled": self.cfg.barge_in_enabled,
            "tts_enabled": self.cfg.tts_enabled,
            "mic_active": self.mic_active,
            "vad_speaking": self.vad_speaking,
            "tts_speaking": self.tts_speaking,
            "partial_transcript": self.partial_transcript,
            "last_intent": self.last_intent,
            "last_latency_ms": round(self.last_latency_ms, 1),
            "barge_in_count": self.barge_in_count,
            "concurrent_qa_count": self.concurrent_qa_count,
            "dialogue": list(self.dialogue)[-25:],
        }
