"""Omni Full-Duplex Interaction Engine for Kinesis (Streaming Voice, Barge-in & Concurrent QA).

Coordinates simultaneous audio/text streaming ingestion, Voice Activity Detection (VAD),
Act-Before-Finish partial triggers, <30ms Barge-in cancellation, Mid-Task Read-Only Q&A
without losing active motor execution, and streaming TTS output state.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from .agent import DualSpeedAgent
from .config import OmniConfig
from .embodiment import SimTabletopAdapter
from .jepa import ActionConditionedJEPA
from .memory import EmbodiedMemory
from .voice_duplex import (
    EmbodiedASRNormalizer,
    LocalTTSSynthesizer,
    PRIORITY_RANK,
    SelfEchoSuppressor,
    SpeechOutputPlanner,
)


STOP_KEYWORDS_ZH = [
    "急停", "停下", "停止", "先停", "暂停", "暫停", "别动", "別動", "等等", "停",
]
STOP_KEYWORDS_EN = [
    "stop", "halt", "freeze", "wait", "pause", "estop",
]
STOP_KEYWORDS = STOP_KEYWORDS_ZH + STOP_KEYWORDS_EN

# Negated-stop continuations ("别停下", "不要停", "don't stop", "without stopping")
_NEGATED_STOP_ZH_RE = re.compile(
    r"(?:别|不要|不用|不必|无需|无须|千万别|千万不要|不|勿)\s*(?:停下|停止|暂停|暫停|中止|中断|打断|停)"
)
_NEGATED_STOP_EN_RE = re.compile(
    r"\b(?:don'?t|do\s+not|never|without|not)\s+(?:stop|stopping|halt|halting|pause|pausing|freeze|wait|interrupt)\b",
    flags=re.IGNORECASE,
)
# Object-scoped exclusion ("千万别动任何杯子", "别动蓝块") is NOT a robot E-Stop!
_OBJ_EXCLUDE_BIEDONG_RE = re.compile(
    r"(?:千万)?(?:别动|不要动|別動)\s*(?:任何|所有|那个|这个|红|蓝|绿|黄|橙|杯|瓶|块|苹果|玻璃|易碎|方块|积木|水果|东西|物体)"
)

READONLY_DIRECTIVE_MARKERS = [
    "不用动手", "别动手", "不要动手", "不用你动", "不用操作", "不用搬", "不用抓", "不用拿", "不用放",
    "只回答", "回答我就行", "直接告诉我", "不用管手里的活",
    "just tell me", "just answer", "only answer", "no need to move", "without moving",
]
_HYPOTHETICAL_QA_ZH_RE = re.compile(r"(?:如果|假如|要是).{2,48}(?:会|能|可以|是否|有没有).{0,24}(?:吗|么|\?|？)")
_HYPOTHETICAL_QA_EN_RE = re.compile(r"\bif\b.{2,60}\b(?:would|will|could|can|is|does)\b.*\?", flags=re.IGNORECASE)

RESUME_KEYWORDS = [
    "继续", "恢复", "接着做", "继续做", "resume", "continue", "go on",
]

QA_MARKERS_ZH = [
    "?", "？", "什么", "在哪", "哪里", "多少", "几个", "哪些", "刚才", "之前",
    "历史", "记忆", "惊奇", "碰撞", "评分", "状态", "为什么", "有没有", "电量", "握力", "姿态",
]
QA_MARKERS_EN = [
    "what", "where", "how", "which", "status", "memory", "history", "surprise", "score", "battery", "force",
]
QA_MARKERS = QA_MARKERS_ZH + QA_MARKERS_EN
_QA_EN_RE = re.compile(r"\b(?:" + "|".join(QA_MARKERS_EN) + r")\b", flags=re.IGNORECASE)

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
    "点赞", "竖大拇指", "大拇指", "摇滚", "比6", "比个6", "手指比心", "弹钢琴", "波浪指",
    "比数字", "thumbs up", "rock on", "piano wave", "count ",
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
    "warehouse", "industrial", "logistics", "park", "grass", "lawn", "kitchen", "optical lab",
]

ARM_MANIP_VERBS = [
    "放到", "放进", "搬到", "移到", "改放", "改拿", "改把", "别拿", "换成",
    "堆叠", "叠到", "倒进", "倒入", "整理桌面", "分类整理", "抓起", "拿起",
    "画圆", "画个", "画一", "画心", "爱心", "五角星", "正方形", "三角形", "8字", "八字", "螺旋", "折线", "彩虹",
    "推", "滑到", "敲", "点按", "摇晃", "摇一摇", "晃一晃", "挥手", "招手", "点头", "扫描桌面",
    "交换", "互换", "对调", "排成", "摆成", "围成", "移动到", "坐标", "保存为", "存为技能", "自定义",
    "put ", "place ", "move ", "stack ", "pour ", "sort ", "pick ", "grab ", "set ", "tidy ", "clear ", "bring ",
    "draw ", "push ", "slide ", "tap ", "knock ", "shake ", "wave ", "swap ", "arrange ", "line up", "orbit ", "trace ",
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
        llm: Any = None,
        cameras: Any = None,
        models: Any = None,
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
        self.llm = llm
        self.cameras = cameras
        self.models = models

        self.duplex_state: str = "IDLE"
        self.mic_active: bool = False
        self.vad_speaking: bool = False
        self.tts_speaking: bool = False
        self.tts_generation_id: int = 0
        self.active_tts_priority: str = "normal"
        self.partial_transcript: str = ""
        self.last_intent: str = "NONE"
        self.last_latency_ms: float = 0.0
        self.barge_in_count: int = 0
        self.concurrent_qa_count: int = 0
        self.tts_cancel_count: int = 0
        self.ambient_deferred_count: int = 0
        self.last_barge_in_cancel_ms: float = 0.0
        self.last_tts_ttfa_ms: float = 0.0
        self.last_asr_first_partial_ms: float = 0.0
        self.asr_engine_active: str = "earlybird_29m"
        self.vad_metrics: Dict[str, Any] = {
            "rms_db": -60.0,
            "noise_floor_db": -44.4,
            "snr_db": 0.0,
            "zcr": 0.0,
        }

        self.echo_suppressor = SelfEchoSuppressor()
        self.local_tts = LocalTTSSynthesizer()

        self.dialogue: Deque[Dict[str, Any]] = deque(maxlen=60)
        self._tts_queue: List[Dict[str, Any]] = []
        self._deferred_ambient: Deque[Tuple[str, str]] = deque(maxlen=3)
        self._tts_cancel_flag: bool = False
        self._tts_cancel_gen_id: int = 0
        self._partial_stop_latched: bool = False
        self._utterance_start_ts: float = 0.0
        self._vlm_cancel_event: Optional[threading.Event] = None
        self.vlm_stream_aborts: int = 0

    def reset(self) -> None:
        self.duplex_state = "IDLE"
        self.vad_speaking = False
        self.tts_speaking = False
        self.active_tts_priority = "normal"
        self.partial_transcript = ""
        self.last_intent = "NONE"
        self.barge_in_count = 0
        self.concurrent_qa_count = 0
        self.tts_cancel_count = 0
        self.ambient_deferred_count = 0
        self.last_barge_in_cancel_ms = 0.0
        self.last_tts_ttfa_ms = 0.0
        self.last_asr_first_partial_ms = 0.0
        self.echo_suppressor.reset()
        self.dialogue.clear()
        self._tts_queue.clear()
        self._deferred_ambient.clear()
        self._tts_cancel_flag = False
        self._tts_cancel_gen_id = 0
        self._partial_stop_latched = False
        self._utterance_start_ts = 0.0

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

    def _cancel_active_tts(self, reason: str = "barge_in") -> bool:
        """Immediately cancel queued/active TTS and any in-flight streaming VLM reply."""
        was_active = bool(self.tts_speaking or self._tts_queue)
        if self._vlm_cancel_event is not None and not self._vlm_cancel_event.is_set():
            self._vlm_cancel_event.set()
            self.vlm_stream_aborts += 1
            was_active = True
        self.tts_generation_id += 1
        self._tts_cancel_gen_id = self.tts_generation_id
        self._tts_queue.clear()
        if was_active:
            self._tts_cancel_flag = True
            self.tts_speaking = False
            self.tts_cancel_count += 1
            self.echo_suppressor.mark_finished(self.tts_generation_id)
        return was_active

    def _enqueue_tts(self, text: str, tag: str = "RUA", priority: str = "normal") -> List[Dict[str, Any]]:
        """Normalize, chunk, arbitrate priority, and queue streaming TTS output."""
        t0 = time.perf_counter()
        pr = priority if priority in PRIORITY_RANK else "normal"

        # Full-duplex politeness: never talk over the human user with ambient telemetry!
        if pr == "ambient":
            if self.vad_speaking or (self.tts_speaking and PRIORITY_RANK.get(self.active_tts_priority, 1) >= 2):
                self._deferred_ambient.append((text, tag))
                self.ambient_deferred_count += 1
                return []

        # Critical / High priority interrupts lower-priority speech cleanly
        if pr in ("critical", "high") and (self.tts_speaking or self._tts_queue):
            self._cancel_active_tts(reason=f"priority_{pr}")

        self.tts_generation_id += 1
        gen_id = self.tts_generation_id
        chunks = SpeechOutputPlanner.plan_utterance(
            raw_text=text,
            gen_id=gen_id,
            tag=tag,
            priority=pr,
            speak=self.cfg.tts_enabled,
            rate=self.cfg.tts_rate,
        )
        if not chunks:
            return []

        # Record spoken text for self-echo cancellation BEFORE audio plays
        full_spoken = " ".join(c["text"] for c in chunks)
        self.echo_suppressor.record_tts(gen_id, full_spoken)

        # Optional server-side 16 kHz local WAV synthesis:
        #   - Cache hits attach inline (<0.05 ms) with zero control-loop latency.
        #   - Cache misses are flagged `needs_server_synth=True` so ws_server synthesizes
        #     them asynchronously in a worker thread without blocking the 25 Hz loop!
        if self.cfg.server_tts_enabled and self.cfg.tts_enabled and self.local_tts.available:
            for c in chunks:
                cached = self.local_tts.get_cached_wav_b64(c["text"], lang=c["lang"], rate=self.cfg.tts_rate)
                if cached is not None:
                    c.update(cached)
                else:
                    c["needs_server_synth"] = True

        if self.cfg.tts_enabled:
            self.tts_speaking = True
            self.active_tts_priority = pr
        self._tts_queue.extend(chunks)
        self.last_tts_ttfa_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return chunks

    def drain_tts_events(self) -> Dict[str, Any]:
        """Collect pending TTS speech chunks and barge-in cancel signals for WebSocket broadcast."""
        items = list(self._tts_queue)
        self._tts_queue.clear()
        cancel = self._tts_cancel_flag
        self._tts_cancel_flag = False
        return {
            "cancel_tts": cancel,
            "cancel_gen_id": self._tts_cancel_gen_id if cancel else 0,
            "active_gen_id": self.tts_generation_id,
            "tts_items": items,
        }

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

    def update_vad_metrics(self, metrics: Dict[str, Any]) -> None:
        """Update live acoustic VAD telemetry (RMS dB, noise floor, SNR, ZCR)."""
        for k in ("rms_db", "noise_floor_db", "snr_db", "zcr"):
            if k in metrics and metrics[k] is not None:
                self.vad_metrics[k] = round(float(metrics[k]), 2)

    def on_vad_start(self) -> Dict[str, Any]:
        """User began speaking: instantly cancel ongoing robot TTS (full-duplex barge-in)."""
        t0 = time.perf_counter()
        self.vad_speaking = True
        self._utterance_start_ts = t0
        self._partial_stop_latched = False
        cancelled = False
        if self.cfg.barge_in_enabled and (self.tts_speaking or self._tts_queue):
            cancelled = self._cancel_active_tts(reason="vad_barge_in")
            self.last_barge_in_cancel_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.update_state_machine()
        return {
            "duplex_state": self.duplex_state,
            "tts_cancelled": cancelled,
            "cancel_gen_id": self._tts_cancel_gen_id if cancelled else 0,
            "barge_in_cancel_ms": self.last_barge_in_cancel_ms,
        }

    def on_vad_end(self) -> None:
        self.vad_speaking = False
        self.partial_transcript = ""
        self._partial_stop_latched = False
        self._utterance_start_ts = 0.0
        # Flush at most the latest deferred ambient notice now that human finished speaking
        if self._deferred_ambient and not self.tts_speaking:
            text, tag = self._deferred_ambient[-1]
            self._deferred_ambient.clear()
            self._enqueue_tts(text, tag, priority="ambient")
        self.update_state_machine()

    def on_tts_started(self, gen_id: Optional[int] = None, chunk_idx: int = 0) -> None:
        if gen_id is not None and int(gen_id) < self.tts_generation_id:
            return
        if self.cfg.tts_enabled:
            self.tts_speaking = True
        self.update_state_machine()

    def on_tts_finished(self, gen_id: Optional[int] = None, chunk_idx: Optional[int] = None) -> Dict[str, Any]:
        """Generation-guarded TTS completion ack (ignores stale callbacks from cancelled utterances)."""
        if gen_id is not None and int(gen_id) < self.tts_generation_id:
            return {"accepted": False, "stale": True, "active_gen_id": self.tts_generation_id}
        self.tts_speaking = False
        self.active_tts_priority = "normal"
        self.echo_suppressor.mark_finished(self.tts_generation_id if gen_id is None else int(gen_id))
        if self._deferred_ambient and not self.vad_speaking:
            text, tag = self._deferred_ambient[-1]
            self._deferred_ambient.clear()
            self._enqueue_tts(text, tag, priority="ambient")
        self.update_state_machine()
        return {"accepted": True, "stale": False, "active_gen_id": self.tts_generation_id}

    @staticmethod
    def _has_active_stop_intent(text: str, partial: bool = False) -> bool:
        """Detect genuine stop/E-Stop commands while filtering negated continuations ('别停下', 'don't stop')
        and object-scoped exclusions ('别动任何杯子')."""
        low = text.lower().strip()
        if not low:
            return False
        masked = _NEGATED_STOP_ZH_RE.sub(" ", low)
        masked = _NEGATED_STOP_EN_RE.sub(" ", masked)
        masked = _OBJ_EXCLUDE_BIEDONG_RE.sub(" ", masked)

        zh_kws = ["急停", "停下", "别动", "別動", "等等"] if partial else STOP_KEYWORDS_ZH
        en_kws = ["stop", "halt", "freeze"] if partial else STOP_KEYWORDS_EN
        if any(kw in masked for kw in zh_kws):
            return True
        for kw in en_kws:
            if re.search(rf"\b{re.escape(kw)}\b", masked):
                return True
        return False

    @staticmethod
    def _is_explicit_readonly_qa(text: str) -> bool:
        """Detect explicit non-action / read-only Q&A directives ('不用动手直接告诉我', '回答我就行别停下')."""
        low = text.lower().strip()
        if not low:
            return False
        has_directive = any(m in low for m in READONLY_DIRECTIVE_MARKERS)
        has_question = ("?" in low) or ("？" in low) or any(m in low for m in QA_MARKERS)
        if has_directive and (has_question or "告诉" in low or "回答" in low or "answer" in low or "tell" in low):
            return True
        if _HYPOTHETICAL_QA_ZH_RE.search(low) or _HYPOTHETICAL_QA_EN_RE.search(low):
            # Pure hypothetical question without a separate post-question action directive
            q_idx = max(low.rfind("？"), low.rfind("?"))
            tail = low[q_idx + 1 :].strip() if q_idx != -1 else ""
            if not tail or any(m in tail for m in READONLY_DIRECTIVE_MARKERS) or not any(v in tail for v in ARM_MANIP_VERBS):
                return True
        return False

    def on_partial_transcript(self, partial_text: str, source: str = "voice", *, revision: Optional[int] = None) -> Dict[str, Any]:
        """Act-Before-Finish: react to streaming partial utterances in <20ms."""
        t0 = time.perf_counter()
        normalized = EmbodiedASRNormalizer.normalize(partial_text, source=source)
        if (revision is not None and revision != self.agent.intent_revision
                and not self._has_active_stop_intent(normalized, partial=True)):
            return {"triggered": None, "stale": True}
        self.partial_transcript = normalized
        self.vad_speaking = bool(self.partial_transcript)
        triggered = None

        if not self.partial_transcript:
            self.update_state_machine()
            return {"triggered": None}

        # Self-echo acoustic feedback guard on partial voice frames
        if self.cfg.echo_suppression_enabled:
            is_echo, echo_score = self.echo_suppressor.check_echo(
                self.partial_transcript,
                tts_speaking=self.tts_speaking,
                source=source,
            )
            if is_echo:
                self.partial_transcript = ""
                self.vad_speaking = False
                self.update_state_machine()
                return {
                    "triggered": "SELF_ECHO_SUPPRESSED",
                    "echo_score": echo_score,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        if self._utterance_start_ts > 0.0:
            self.last_asr_first_partial_ms = round((t0 - self._utterance_start_ts) * 1000.0, 1)
            self._utterance_start_ts = 0.0

        # 1. Immediate stop-word reflex before sentence finishes (negation-safe!)
        if self.cfg.barge_in_enabled and not self._partial_stop_latched:
            if self._has_active_stop_intent(self.partial_transcript, partial=True):
                self._partial_stop_latched = True
                self.barge_in_count += 1
                self._cancel_active_tts(reason="partial_estop")
                self.agent.suspend_active(f"流式半句急停触发：「{self.partial_transcript}」", estop=True)
                if self.dexhand is not None:
                    self.dexhand.emergency_stop(keep_grip=True)
                if self.desktop_robot is not None:
                    self.desktop_robot.emergency_stop()
                if self.quadruped is not None:
                    self.quadruped.emergency_stop()
                ms = (time.perf_counter() - t0) * 1000.0
                self.last_latency_ms = ms
                self.last_barge_in_cancel_ms = round(ms, 3)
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
        if low.strip(" ，。！,.!") in RESUME_KEYWORDS:
            return "RESUME"

        # Explicit read-only / non-action Q&A guard ("不用动手直接告诉我", "回答我就行别停下手里的活")
        if self._is_explicit_readonly_qa(text):
            return "READ_ONLY_QA"

        # Check multi-embodiment direct queries vs single-device commands vs compound missions
        is_qa = any(m in low for m in QA_MARKERS_ZH) or bool(_QA_EN_RE.search(low))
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

        # Check saved custom skill match first (always route through DualSpeedAgent!)
        has_custom_skill = self.agent.custom_skills.match_utterance(text) is not None
        if has_custom_skill and not is_qa:
            return "REDIRECT" if self.agent.is_busy() else "NEW_TASK"

        # Single-channel fast path ONLY when exclusively one secondary device/terrain is addressed
        # AND no open-ended custom geometry/coordinate/LLM synthesis is needed!
        has_open_secondary = any(
            k in low
            for k in (
                "正方形", "三角形", "圆圈", "画圆", "8字", "八字", "航点", "坐标", "旁边", "附近",
                "自定义", "关节", "[", "(", "（", "square", "triangle", "circle", "figure8", "waypoint",
                "sequence", "custom",
            )
        )
        if secondary_hits == 1 and not has_arm_action and not has_compound and not is_qa and not has_open_secondary:
            if has_env_switch:
                return "ENVIRONMENT_SWITCH"
            if has_quad_ref:
                return "QUADRUPED_CMD"
            if has_desktop_ref:
                return "DESKTOP_ROBOT_CMD"
            if has_dexhand_ref:
                return "DEXHAND_CMD"

        # Compound / cross-embodiment / open-secondary mission -> route directly into unified DualSpeedAgent planner!
        if (secondary_hits >= 2 or (secondary_hits >= 1 and (has_arm_action or has_open_secondary))) and not is_qa:
            return "REDIRECT" if self.agent.is_busy() else "NEW_TASK"

        # Check pure stop/pause (negation-safe! Never triggers on '别停下' or '别动任何杯子')
        has_stop = self._has_active_stop_intent(text, partial=False)
        has_target = (self.env.resolve_object(low) is not None) or (self.env.resolve_zone(low) is not None)
        if has_stop and not has_target:
            return "HARD_STOP"

        # Check concurrent Read-Only Q&A (must NOT disturb active task!)
        is_imperative = any(
            v in low
            for v in ARM_MANIP_VERBS
        ) or (("把" in low) and any(v in low for v in ["抓", "拿", "放", "叠", "倒"]))
        if is_qa and not is_imperative:
            return "READ_ONLY_QA"

        # Check Fast-Loop direct nudge (ONLY for short directional micro-nudges WITHOUT explicit distance/object/push/coords!)
        has_explicit_measure = bool(re.search(r"\d+\s*(?:cm|mm|m|厘米|毫米|公分|米)", low))
        if (
            any(m in low for m in NUDGE_MARKERS)
            and not is_imperative
            and not has_target
            and not has_explicit_measure
            and "(" not in low
            and "（" not in low
        ):
            return "DIRECT_NUDGE"

        # If robot is already busy (or paused from partial stop), new command is a REDIRECT / BARGE-IN
        if self.agent.is_busy() or has_stop:
            return "REDIRECT"

        return "NEW_TASK"

    async def on_final_transcript(self, text: str, source: str = "voice", *, revision: Optional[int] = None) -> Dict[str, Any]:
        """Process finalized utterance through the Full-Duplex Intent Arbiter."""
        t0 = time.perf_counter()
        cleaned = EmbodiedASRNormalizer.normalize(text, source=source)
        if revision is not None and revision != self.agent.intent_revision and self._classify_intent(cleaned) != "HARD_STOP":
            return {"ok": False, "stale": True, "intent": "STALE_ASR"}
        was_partial_stop = self._partial_stop_latched
        self.partial_transcript = ""
        self.vad_speaking = False
        self._partial_stop_latched = False
        self._utterance_start_ts = 0.0
        if not cleaned:
            return {"ok": False, "intent": "EMPTY"}

        # Self-echo acoustic feedback guard (stops speaker bleed from triggering fake turns/E-Stops)
        if self.cfg.echo_suppression_enabled and not was_partial_stop:
            is_echo, echo_score = self.echo_suppressor.check_echo(
                cleaned,
                tts_speaking=self.tts_speaking,
                source=source,
            )
            if is_echo:
                ms = (time.perf_counter() - t0) * 1000.0
                self.last_intent = "SELF_ECHO_SUPPRESSED"
                self.update_state_machine()
                return {
                    "ok": False,
                    "intent": "SELF_ECHO_SUPPRESSED",
                    "suppressed_text": cleaned,
                    "echo_score": echo_score,
                    "latency_ms": ms,
                }

        intent = self._classify_intent(cleaned)
        self.last_intent = intent

        self._append_dialogue("user", cleaned, f"{source.upper()}·{intent}")
        self.memory.record_event("speech", f"用户({intent})：{cleaned}", self.env.sim_time)

        # Cancel any stale robot speech on user turn
        if self.cfg.barge_in_enabled and (self.tts_speaking or self._tts_queue):
            self._cancel_active_tts(reason="user_turn")

        # 1. HARD STOP (synchronized across Arm + Dexterous Hand + Desktop Robot)
        if intent == "HARD_STOP":
            if not was_partial_stop or not self.env.estop_active or source == "button":
                self.barge_in_count += 1
                self.agent.suspend_active(f"语音安全急停：{cleaned}", estop=True)
            if self.dexhand is not None:
                self.dexhand.emergency_stop(keep_grip=True)
            if self.desktop_robot is not None:
                self.desktop_robot.emergency_stop()
            if self.quadruped is not None:
                self.quadruped.emergency_stop()
            held = self.env.held_object_id
            held_obj = self.env.objects.get(held) if held else None
            hold_note = f"（安全握持「{held_obj.name_zh}」防跌落）" if held_obj is not None else ""
            reply = f"已立即联动全设备安全急停{hold_note}，说「继续」即可断点恢复。"
            if self.agent.hardware_fault():
                reply = "已锁定机械臂控制并请求停止。请检查设备，复位网桥后重新连接。"
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "FAST·ESTOP", ms)
            self._enqueue_tts(reply, "ESTOP", priority="critical")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "latency_ms": ms, "already_halted": was_partial_stop}

        if self.agent.motion_blocked and intent not in ("RESUME", "READ_ONLY_QA"):
            return {"ok": False, "intent": intent, "reply": "保持中，请先确认设备状态并明确说「继续」。"}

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
            visual_qa_markers = (
                "画面", "镜头", "看到", "看见", "图里", "照片", "拍到", "长什么样",
                "安全隐患", "风险", "观察", "描述", "视角",
                "what do you see", "describe", "camera", "visual", "image", "look at", "hazard",
            )
            wants_visual_vlm = any(m in low_q for m in visual_qa_markers)
            live_imgs: List[Tuple[str, bytes]] = []
            if self.cameras is not None:
                for cid in ("exo", "wrist"):
                    raw_j = self.cameras.get_latest_jpeg(cid)
                    if raw_j:
                        live_imgs.append((cid, raw_j))

            vlm_streamed = False
            vlm_meta: Dict[str, Any] = {}
            tag = "QA-CONCURRENT" if self.agent.is_busy() else "QA-MEMORY"
            answer = ""

            if (
                self.llm is not None
                and self.llm.is_remote_enabled()
                and (wants_visual_vlm or (live_imgs and not any(m in low_q for m in QUADRUPED_MARKERS + DESKTOP_ROBOT_MARKERS + DEXHAND_MARKERS)))
            ):
                obs = self.agent.observe()
                extra_ctx = {
                    "environment": self.terrain.snapshot() if self.terrain is not None else {},
                    "dexhand": self.dexhand.get_state() if self.dexhand is not None else {},
                    "desktop_robot": self.desktop_robot.get_state() if self.desktop_robot is not None else {},
                    "quadruped": self.quadruped.get_state() if self.quadruped is not None else {},
                    "jepa_safety": dict(self.agent.safety_gate_stats),
                    "vision_detections": (
                        list(getattr(self.models, "latest_detections", {}).get("exo", []))[:6]
                        if self.models is not None
                        else []
                    ),
                }
                cancel_ev = threading.Event()
                self._vlm_cancel_event = cancel_ev
                tag = "QA-VLM-CONCURRENT" if self.agent.is_busy() else "QA-VLM-MULTIMODAL"

                def _on_clause(clause_text: str) -> None:
                    if not cancel_ev.is_set():
                        self._enqueue_tts(clause_text, tag, priority="normal")

                try:
                    vlm_meta = await self.llm.answer_multimodal_qa_stream(
                        cleaned,
                        obs,
                        extra_ctx=extra_ctx,
                        images=live_imgs or None,
                        on_clause=_on_clause,
                        cancel_event=cancel_ev,
                    )
                    if vlm_meta.get("ok") and vlm_meta.get("answer"):
                        answer = str(vlm_meta["answer"])
                        vlm_streamed = True
                finally:
                    if self._vlm_cancel_event is cancel_ev:
                        self._vlm_cancel_event = None

            if not answer:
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
                    obs = self.agent.observe()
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
            if self.agent.is_busy():
                answer = f"[任务不停机并发回复] {answer}"
            self._append_dialogue("rua", answer, tag, ms)
            self.memory.record_event("qa", f"并发只读问答：{cleaned}", self.env.sim_time)
            if not vlm_streamed:
                self._enqueue_tts(answer.replace("[任务不停机并发回复] ", ""), tag)
            self.update_state_machine()
            out_qa: Dict[str, Any] = {"ok": True, "intent": intent, "reply": answer, "latency_ms": ms}
            if vlm_streamed:
                out_qa["vlm"] = vlm_meta
            return out_qa

        # 4. DIRECT FAST NUDGE
        if intent == "DIRECT_NUDGE":
            reply = self.agent.fast_direct_nudge(cleaned) or "已执行微调。"
            ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = ms
            self._append_dialogue("rua", reply, "FAST·NUDGE", ms)
            self._enqueue_tts(reply, "FAST", priority="high")
            self.update_state_machine()
            return {"ok": True, "intent": intent, "reply": reply, "latency_ms": ms}

        # 5. REDIRECT (Barge-In Mid-Motion Replan) or NEW_TASK
        is_redirect = intent == "REDIRECT"
        if is_redirect:
            self.barge_in_count += 1
        plan_out = await self.agent.plan_and_dispatch(cleaned, is_redirect=is_redirect)
        if plan_out.get("stale"):
            return {**plan_out, "intent": "STALE_PLAN"}
        final_intent = str(plan_out.get("intent_override") or intent)
        self.last_intent = final_intent
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_latency_ms = ms
        if final_intent == "READ_ONLY_QA":
            self.concurrent_qa_count += 1
            tag = "QA-VLM"
        else:
            tag = "BARGE-IN·REPLAN" if is_redirect else f"SLOW·{plan_out.get('planner', 'HTN').upper()}"
        self._append_dialogue("rua", plan_out["reply"], tag, ms)
        self._enqueue_tts(plan_out["reply"], tag, priority="high" if is_redirect else "normal")
        self.update_state_machine()
        return {
            "ok": plan_out["ok"],
            "intent": final_intent,
            "planner": plan_out.get("planner", "local_htn_v2"),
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
        if self._has_active_stop_intent(text, partial=False) or "立正" in low:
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
        if self._has_active_stop_intent(text, partial=False) or any(k in low for k in ["立正", "stand"]):
            cmd = {"action": "stop"}
        elif any(k in low for k in ["看看", "看", "盯", "注视", "look at", "watch", "track"]):
            obj = self.env.resolve_object(low)
            oid_resolved = obj if isinstance(obj, str) else (obj.obj_id if obj is not None else None)
            target = oid_resolved if oid_resolved is not None else ("arm_ee" if any(k in low for k in ["臂", "arm", "手", "gripper"]) else "red_mug")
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
        elif any(k in low for k in ["点赞", "竖大拇指", "大拇指", "thumbs up", "thumb up"]):
            gesture = "thumbs_up"
        elif any(k in low for k in ["摇滚", "rock"]):
            gesture = "rock"
        elif any(k in low for k in ["比6", "比个6", "六", "shaka", "call six"]):
            gesture = "call_six"
        elif any(k in low for k in ["比心", "finger heart", "heart pinch"]):
            gesture = "heart_pinch"
        elif any(k in low for k in ["弹钢琴", "波浪指", "钢琴", "piano"]):
            gesture = "piano_wave"
        elif any(k in low for k in ["数字1", "比1", "比个1", "count 1", "one finger"]):
            gesture = "count_1"
        elif any(k in low for k in ["数字2", "比2", "比个2", "count 2", "two finger"]):
            gesture = "count_2"
        elif any(k in low for k in ["数字3", "比3", "比个3", "count 3", "three finger"]):
            gesture = "count_3"
        elif any(k in low for k in ["数字4", "比4", "比个4", "count 4", "four finger"]):
            gesture = "count_4"
        elif any(k in low for k in ["数字5", "比5", "比个5", "count 5", "five finger"]):
            gesture = "count_5"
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
            tag = str(evt.get("tag", "AGENT"))
            self._append_dialogue("rua", evt["text"], tag)
            is_alert = any(k in tag.upper() for k in ("JEPA", "SAFETY", "BLOCK", "ALERT", "SLIP"))
            self._enqueue_tts(evt["text"], tag, priority="high" if is_alert else "ambient")

    def get_voice_telemetry(self) -> Dict[str, Any]:
        return {
            "duplex_state": self.update_state_machine(),
            "asr_engine_active": self.asr_engine_active,
            "active_tts_gen_id": self.tts_generation_id,
            "tts_queue_depth": len(self._tts_queue),
            "tts_cancel_count": self.tts_cancel_count,
            "echo_suppressed_count": self.echo_suppressor.suppressed_count,
            "ambient_deferred_count": self.ambient_deferred_count,
            "barge_in_count": self.barge_in_count,
            "concurrent_qa_count": self.concurrent_qa_count,
            "last_latency_ms": round(self.last_latency_ms, 2),
            "last_barge_in_cancel_ms": round(self.last_barge_in_cancel_ms, 3),
            "last_tts_ttfa_ms": round(self.last_tts_ttfa_ms, 2),
            "last_asr_first_partial_ms": round(self.last_asr_first_partial_ms, 1),
            "vad": dict(self.vad_metrics),
            "local_tts": self.local_tts.snapshot(),
            "config": {
                "echo_suppression_enabled": self.cfg.echo_suppression_enabled,
                "smart_endpointing": self.cfg.smart_endpointing,
                "server_tts_enabled": self.cfg.server_tts_enabled,
                "tts_rate": self.cfg.tts_rate,
                "vad_sensitivity": self.cfg.vad_sensitivity,
                "vad_silence_ms": self.cfg.vad_silence_ms,
                "vad_fast_silence_ms": self.cfg.vad_fast_silence_ms,
            },
        }

    def snapshot(self) -> Dict[str, Any]:
        return {
            "duplex_state": self.update_state_machine(),
            "full_duplex": self.cfg.full_duplex,
            "act_before_finish": self.cfg.act_before_finish,
            "barge_in_enabled": self.cfg.barge_in_enabled,
            "tts_enabled": self.cfg.tts_enabled,
            "server_tts_enabled": self.cfg.server_tts_enabled,
            "echo_suppression_enabled": self.cfg.echo_suppression_enabled,
            "mic_active": self.mic_active,
            "vad_speaking": self.vad_speaking,
            "tts_speaking": self.tts_speaking,
            "active_tts_gen_id": self.tts_generation_id,
            "partial_transcript": self.partial_transcript,
            "last_intent": self.last_intent,
            "last_latency_ms": round(self.last_latency_ms, 1),
            "barge_in_count": self.barge_in_count,
            "barge_in_cancel_ms": round(self.last_barge_in_cancel_ms, 2),
            "tts_ttfa_ms": round(self.last_tts_ttfa_ms, 2),
            "tts_cancel_count": self.tts_cancel_count,
            "echo_suppressed_count": self.echo_suppressor.suppressed_count,
            "concurrent_qa_count": self.concurrent_qa_count,
            "vad_metrics": dict(self.vad_metrics),
            "dialogue": list(self.dialogue)[-25:],
        }
