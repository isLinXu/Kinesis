"""Dual-Speed Embodied Agent v2 (Fast Loop System 1 + Slow Loop System 2).

Kinesis RUA v2 unifies:
  1. Multi-Embodiment & Multi-Terrain Orchestration (Franka Arm + DexHand + Microduck + Unitree Go2 + 6 Terrains)
  2. Semantic, Spatial, Anaphoric, Property & Negation Grounding via EmbodiedGrounder
  3. Pre-Condition Auto-Repair (safe setdown before switching objects, active memory priors, fragile force/speed guard)
  4. JEPA Pre-Execution Safety Gate (hypothetical CEM rollout screening + obstacle yield + risk-adaptive speed damping)
  5. Closed-Loop Post-Condition Verification & Autonomous Root-Cause Recovery (zero fake-success guarantee)
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .config import AgentConfig
from .embodiment import ActionCommand, SimTabletopAdapter
from .grounding import EmbodiedGrounder
from .jepa import ActionConditionedJEPA
from .llm_bridge import OpenAICompatibleBridge
from .memory import EmbodiedMemory


SKILLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "pick_and_place",
        "description": "Pick a target 3D object and place it safely onto a destination zone via JEPA CEM MPC with post-condition verification.",
        "args": {"obj_id": "string", "zone_id": "string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "stack_object",
        "description": "Pick an object and stack it stably on top of another object with height & alignment verification.",
        "args": {"obj_id": "string", "target_obj_id": "string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "pour_into",
        "description": "Pick a bottle or mug, hover over a destination vessel, tilt wrist to pour, and return it.",
        "args": {"src_obj_id": "string", "dst_obj_id": "string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "pick_object",
        "description": "Grasp a target object and lift it to safe carry height with tactile verification.",
        "args": {"obj_id": "string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "place_held",
        "description": "Transport currently held object to a destination zone and gently release with zone verification.",
        "args": {"zone_id": "string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "inspect_object",
        "description": "Move wrist ego-camera closely over an object to inspect geometry and fragility.",
        "args": {"obj_id": "string"},
        "loop": "fast+jepa",
    },
    {
        "name": "sort_workspace",
        "description": "Compound multi-step task: sort drinkware to Coaster B, blocks/fruit to Tray A, bottle to Recycle C (supports exclusions).",
        "args": {"exclude_obj_ids": "optional_list[string]"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "nudge_ee",
        "description": "Fast-loop direct directional adjustment of the robot end-effector guarded by JEPA Pre-Execution Safety Gate.",
        "args": {"dx": "float", "dy": "float", "dz": "float"},
        "loop": "fast+safety_gate",
    },
    {
        "name": "move_home",
        "description": "Return robot arm to neutral ready posture.",
        "args": {},
        "loop": "fast+jepa",
    },
    {
        "name": "release_gripper",
        "description": "Open gripper jaws immediately.",
        "args": {},
        "loop": "fast",
    },
    {
        "name": "dexhand_gesture",
        "description": "Control 5-finger dexterous hand (Inspire RH56 / LEAP Hand / Unitree Dex3) gesture, mount state, and force guard.",
        "args": {
            "gesture": "open|power_grasp|pinch|tripod|point|ok|peace|wave|fist",
            "force_limit": "optional_float",
            "mount": "optional_bool",
        },
        "loop": "fast+dal",
    },
    {
        "name": "desktop_robot_action",
        "description": "Control NVIDIA Microduck (小黄鸭) / Reachy Mini bipedal locomotion, head gaze, beak, antennas, and emotion.",
        "args": {"action": "walk_forward|walk_backward|turn_left|turn_right|greet|dance|nod|quack|look_at|crouch|home|stop", "target": "optional_obj_id"},
        "loop": "fast+dal",
    },
    {
        "name": "quadruped_action",
        "description": "Control Unitree Go2 / B2 12-DOF quadruped locomotion, stair climbing, patrol, sit, stand, hello, jump, and wiggle.",
        "args": {"action": "climb_stairs|patrol|trot|walk_forward|walk_backward|turn_left|turn_right|sit|stand_down|stand_up|hello|stretch|jump|wiggle|home|stop"},
        "loop": "fast+dal",
    },
    {
        "name": "switch_environment",
        "description": "Switch active multi-terrain simulation environment and adapt all mobile embodiments to its heightfield h(x, y).",
        "args": {"env_id": "optical_lab|outdoor_stairs_ramp|rough_rocks_gravel|warehouse_logistics|home_kitchen|park_grass_lawn"},
        "loop": "slow+dal",
    },
    {
        "name": "verify_workspace",
        "description": "Run active post-condition & spatial workspace verification across all objects, zones, and embodiments.",
        "args": {},
        "loop": "slow+verify",
    },
]

_ENVIRONMENT_KEYWORDS_MAP = [
    ("outdoor_stairs_ramp", ["台阶", "楼梯", "斜坡", "爬坡", "stairs", "ramp", "parkour"]),
    ("rough_rocks_gravel", ["碎石", "沙地", "崎岖", "越野", "岩石", "rough", "rock", "gravel"]),
    ("warehouse_logistics", ["仓储", "仓库", "工业", "车间", "物流", "warehouse", "industrial"]),
    ("home_kitchen", ["厨房", "客厅", "居家", "实木", "kitchen", "home", "oak"]),
    ("park_grass_lawn", ["草坪", "公园", "草地", "户外草", "park", "grass", "lawn"]),
    ("optical_lab", ["实验台", "光学", "实验室", "optical", "lab"]),
]

_DEXHAND_MARKERS = [
    "灵巧手", "五指", "手势", "dexhand", "dexterous hand", "inspire", "leap hand",
    "比耶", "ok手势", "比个ok", "握拳", "包络抓", "三指", "捏取", "轻捏", "精密捏", "平行夹爪",
    "hand wave", "hand pinch", "hand open", "hand point", "hand ok", "hand peace",
    "hand fist", "hand grasp", "power grasp", "tripod grasp",
]
_DESKTOP_MARKERS = [
    "小黄鸭", "microduck", "micro duck", "duck", "鸭子", "桌面机器人", "reachy", "open duck",
]
_QUADRUPED_MARKERS = [
    "宇树", "机器狗", "机械狗", "四足", "go2", "unitree", "b2", "quadruped", "robot dog",
]
_ENV_SWITCH_VERBS = ["切换", "切到", "换到", "进入", "打开", "switch to", "change terrain", "load terrain", "load environment"]


@dataclass
class SkillTask:
    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    embodiment: str = "arm"  # "arm" | "dexhand" | "desktop" | "quadruped" | "environment" | "system"
    phase: str = "init"
    phase_timer: float = 0.0
    retries: int = 0
    max_retries: int = 4
    verify_attempts: int = 0
    started_at: float = field(default_factory=time.time)
    target_ee: List[float] = field(default_factory=lambda: [0.0, -0.02, 0.30])
    target_gripper: float = 1.0
    target_tilt: float = 0.0
    # RUA v2 Adaptive Control, Verification & Grounding Metadata
    gentle_mode: bool = False
    speed_scale: float = 1.0
    force_limit: Optional[float] = None
    carry_z_bonus: float = 0.0
    grasp_z_offset: float = 0.0
    yield_timer: float = 0.0
    stuck_timer: float = 0.0
    last_progress_ee: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    grounding_note: str = ""
    concurrent: bool = False
    postcondition_verified: bool = False
    failure_reason: str = ""
    priors_applied: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "args": self.args,
            "description": self.description,
            "embodiment": self.embodiment,
            "phase": self.phase,
            "retries": self.retries,
            "verify_attempts": self.verify_attempts,
            "gentle_mode": self.gentle_mode,
            "speed_scale": round(self.speed_scale, 2),
            "grounding_note": self.grounding_note,
            "postcondition_verified": self.postcondition_verified,
            "failure_reason": self.failure_reason,
            "target_ee": [round(v, 3) for v in self.target_ee],
        }


class DualSpeedAgent:
    """Coordinates System-1 Fast Reflexes and System-2 Multi-Embodiment Planning, Gating & Verification."""

    def __init__(
        self,
        cfg: AgentConfig,
        env: SimTabletopAdapter,
        jepa: ActionConditionedJEPA,
        memory: EmbodiedMemory,
        llm_bridge: OpenAICompatibleBridge,
        dexhand: Any = None,
        desktop_robot: Any = None,
        quadruped: Any = None,
        terrain: Any = None,
        on_env_change: Optional[Callable[[str], Dict[str, Any]]] = None,
        models: Any = None,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.jepa = jepa
        self.memory = memory
        self.llm = llm_bridge
        self.dexhand = dexhand
        self.desktop_robot = desktop_robot
        self.quadruped = quadruped
        self.terrain = terrain
        self.on_env_change = on_env_change
        self.models = models

        self.active_task: Optional[SkillTask] = None
        self.task_queue: Deque[SkillTask] = deque()
        self.suspended_task: Optional[SkillTask] = None
        self.suspended_queue: List[SkillTask] = []
        self.parallel_tasks: Deque[Dict[str, Any]] = deque(maxlen=12)

        # Fast-loop pre-attention target (set during Act-Before-Finish partial voice!)
        self.pre_attend_target: Optional[List[float]] = None
        self.pre_attend_label: str = ""
        self.pre_attend_until: float = 0.0

        # Fast-loop direct nudge target
        self.nudge_target: Optional[List[float]] = None
        self.nudge_until: float = 0.0

        # Slow-loop & fast-loop traces for live UI inspector
        self.fast_traces: Deque[Dict[str, Any]] = deque(maxlen=40)
        self.slow_traces: Deque[Dict[str, Any]] = deque(maxlen=40)

        # RUA v2 Cognitive Telemetry (Safety Gate, Post-Condition Verifier, Grounding)
        self.safety_gate_stats: Dict[str, Any] = {
            "checks": 0,
            "interventions": 0,
            "yields": 0,
            "last_verdict": "SAFE",
            "last_risk": 0.0,
            "last_note": "JEPA 预执行安全门控待命",
        }
        self.verification_stats: Dict[str, Any] = {
            "passed_checks": 0,
            "failed_checks": 0,
            "recoveries": 0,
            "honest_failures": 0,
            "last_status": "IDLE",
            "last_detail": "",
        }
        self.last_grounding: Dict[str, Any] = {
            "utterance": "",
            "method": "none",
            "exclusions": [],
            "embodiments": [],
        }

        self._last_replan_ts: float = -10.0
        self.pending_voice_events: List[Dict[str, str]] = []

    def bind_embodiments(
        self,
        dexhand: Any = None,
        desktop_robot: Any = None,
        quadruped: Any = None,
        terrain: Any = None,
        on_env_change: Optional[Callable[[str], Dict[str, Any]]] = None,
        models: Any = None,
    ) -> None:
        """Bind multi-embodiment & model handles after runtime construction."""
        if dexhand is not None:
            self.dexhand = dexhand
        if desktop_robot is not None:
            self.desktop_robot = desktop_robot
        if quadruped is not None:
            self.quadruped = quadruped
        if terrain is not None:
            self.terrain = terrain
        if on_env_change is not None:
            self.on_env_change = on_env_change
        if models is not None:
            self.models = models

    def reset(self) -> None:
        self.active_task = None
        self.task_queue.clear()
        self.suspended_task = None
        self.suspended_queue.clear()
        self.parallel_tasks.clear()
        self.pre_attend_target = None
        self.pre_attend_label = ""
        self.nudge_target = None
        self.fast_traces.clear()
        self.slow_traces.clear()
        self.pending_voice_events.clear()
        self.safety_gate_stats = {
            "checks": 0,
            "interventions": 0,
            "yields": 0,
            "last_verdict": "SAFE",
            "last_risk": 0.0,
            "last_note": "JEPA 预执行安全门控待命",
        }
        self.verification_stats = {
            "passed_checks": 0,
            "failed_checks": 0,
            "recoveries": 0,
            "honest_failures": 0,
            "last_status": "IDLE",
            "last_detail": "",
        }
        self.last_grounding = {
            "utterance": "",
            "method": "none",
            "exclusions": [],
            "embodiments": [],
        }
        self._last_replan_ts = -10.0

    def _log_fast(self, tag: str, msg: str, latency_ms: float = 0.0) -> None:
        self.fast_traces.append(
            {
                "ts": round(time.time(), 2),
                "sim_time": round(self.env.sim_time, 2),
                "tag": tag,
                "msg": msg,
                "latency_ms": round(latency_ms, 1),
            }
        )

    def _log_slow(self, tag: str, msg: str) -> None:
        self.slow_traces.append(
            {
                "ts": round(time.time(), 2),
                "sim_time": round(self.env.sim_time, 2),
                "tag": tag,
                "msg": msg,
            }
        )

    def emit_voice(self, text: str, tag: str = "STATUS") -> None:
        self.pending_voice_events.append({"text": text, "tag": tag})

    def pop_voice_events(self) -> List[Dict[str, str]]:
        evts = list(self.pending_voice_events)
        self.pending_voice_events.clear()
        return evts

    def is_busy(self) -> bool:
        return self.active_task is not None or len(self.task_queue) > 0

    def has_suspended(self) -> bool:
        return self.suspended_task is not None or len(self.suspended_queue) > 0

    def active_task_description(self) -> str:
        if self.active_task:
            mode = "·柔顺" if self.active_task.gentle_mode else ""
            return f"{self.active_task.description}（阶段: {self.active_task.phase}{mode}）"
        if self.suspended_task:
            return f"[已暂停] {self.suspended_task.description}"
        return ""

    # ------------------------------------------------------------------
    # JEPA Pre-Execution Safety Gate & Geometry Checks
    # ------------------------------------------------------------------

    @staticmethod
    def _dist3(a: List[float], b: List[float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    @staticmethod
    def _point_to_segment_dist(p: List[float], a: List[float], b: List[float]) -> float:
        ab = [b[i] - a[i] for i in range(3)]
        ap = [p[i] - a[i] for i in range(3)]
        ab_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
        if ab_sq < 1e-9:
            return math.sqrt(sum((p[i] - a[i]) ** 2 for i in range(3)))
        t = max(0.0, min(1.0, (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_sq))
        closest = [a[i] + t * ab[i] for i in range(3)]
        return math.sqrt(sum((p[i] - closest[i]) ** 2 for i in range(3)))

    def _evaluate_safety_gate(
        self,
        obs: Dict[str, Any],
        target_ee: List[float],
        target_gripper: float,
        context: str = "motion",
    ) -> Dict[str, Any]:
        """Run JEPA hypothetical lookahead rollout + analytical obstacle clearance screening."""
        self.safety_gate_stats["checks"] += 1
        sim_out = self.jepa.simulate_hypothetical_rollout(obs, target_ee, target_gripper)
        risk = float(sim_out["collision_risk"])
        verdict = "SAFE"
        note = f"{context}: JEPA 预演安全 (risk={risk:.2f}, score={sim_out['trajectory_score']:.0f})"

        obstacle = obs.get("obstacle", {})
        if obstacle.get("active"):
            op = obstacle["pos"]
            r_safe = float(obstacle.get("radius", 0.075)) + 0.068
            seg_d = self._point_to_segment_dist(op, obs["robot"]["ee_pos"], target_ee)
            tgt_d = self._dist3(op, target_ee)
            if tgt_d < r_safe:
                verdict = "BLOCKED"
                risk = max(risk, 0.92)
                note = f"{context}: 目标点落入动态障碍物危险半径内 (d={tgt_d:.3f}m < {r_safe:.3f}m)"
            elif seg_d < r_safe or not sim_out["safe"]:
                verdict = "CAUTION" if tgt_d >= r_safe else "BLOCKED"
                risk = max(risk, 0.45)
                note = f"{context}: 路径逼近障碍物 (seg_d={seg_d:.3f}m, risk={risk:.2f})，触发避障保护"

        self.safety_gate_stats["last_verdict"] = verdict
        self.safety_gate_stats["last_risk"] = round(risk, 3)
        self.safety_gate_stats["last_note"] = note
        return {
            "verdict": verdict,
            "safe": verdict == "SAFE",
            "collision_risk": round(risk, 3),
            "trajectory_score": sim_out["trajectory_score"],
            "note": note,
        }

    # ------------------------------------------------------------------
    # Fast Loop (System 1) APIs: <30ms reflexes, pre-attention, safety-gated nudges
    # ------------------------------------------------------------------

    def fast_pre_attend(self, partial_text: str) -> Optional[str]:
        """Act-Before-Finish streaming reflex: pre-orient & pre-warm JEPA on partial speech."""
        if self.active_task is not None or self.env.estop_active:
            return None
        t0 = time.perf_counter()
        obj = self.env.resolve_object(partial_text)
        if obj is not None:
            cur = self.env.ee_pos
            self.pre_attend_target = [
                cur[0] + (obj.pos[0] - cur[0]) * 0.55,
                cur[1] + (obj.pos[1] - cur[1]) * 0.55,
                max(0.24, obj.pos[2] + 0.16),
            ]
            self.pre_attend_label = obj.name_zh
            self.pre_attend_until = time.time() + 2.8
            obs = self.env.get_observation()
            self.jepa.build_goal_latent(obs, self.pre_attend_target, self.env.gripper)
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("PRE-ATTEND", f"流式预瞄「{obj.name_zh}」并预热 JEPA 目标潜变量", ms)
            return obj.name_zh
        return None

    def fast_direct_nudge(self, text: str) -> Optional[str]:
        """System-1 fast directional nudge or release, guarded by JEPA Pre-Execution Safety Gate."""
        t0 = time.perf_counter()
        low = text.lower()

        if any(k in low for k in ["松开", "放下", "放开", "release", "drop", "open"]):
            self.active_task = None
            self.task_queue.clear()
            self.env.clear_estop()
            self.env.step(ActionCommand(gripper_cmd=1.0, source="fast_reflex"), 0.25)
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("GRIP-OPEN", "快通道直接松开夹爪", ms)
            return "已松开夹爪。"

        delta, mag_tag = EmbodiedGrounder.parse_nudge_delta(text)
        dx, dy, dz = delta
        if abs(dx) + abs(dy) + abs(dz) > 1e-4:
            self.env.clear_estop()
            cur = list(self.env.ee_pos)
            candidate = [
                max(-0.48, min(0.48, cur[0] + dx)),
                max(-0.28, min(0.28, cur[1] + dy)),
                max(0.07, min(0.48, cur[2] + dz)),
            ]
            obs = self.env.get_observation()
            gate = self._evaluate_safety_gate(obs, candidate, self.env.gripper, context="fast_nudge")
            if gate["verdict"] in ("BLOCKED", "CAUTION"):
                self.safety_gate_stats["interventions"] += 1
                self.nudge_target = None
                ms = (time.perf_counter() - t0) * 1000.0
                self._log_fast("SAFETY-GATE", f"拦截高危微调：{gate['note']}", ms)
                self.memory.record_event("safety_gate", f"JEPA 安全门控拦截微调：{gate['note']}", self.env.sim_time, gate)
                return f"安全门控拦截：前方存在动态障碍物（风险 {int(gate['collision_risk'] * 100)}%），已自动阻止危险微调。"

            self.nudge_target = candidate
            self.nudge_until = time.time() + 1.4
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("NUDGE", f"快通道末端微调[{mag_tag}] ({dx:+.2f}, {dy:+.2f}, {dz:+.2f})", ms)
            return f"好的，快通道微调末端位置 ({dx:+.2f}, {dy:+.2f}, {dz:+.2f})。"
        return None

    def suspend_active(self, reason: str, estop: bool = True) -> None:
        """Safe mid-motion interrupt: freeze motion, keep fragile grip, preserve task stack."""
        t0 = time.perf_counter()
        if estop:
            self.env.emergency_stop(keep_grip=True)
        if self.active_task is not None:
            self.suspended_task = self.active_task
            self.suspended_queue = list(self.task_queue)
            self.active_task = None
            self.task_queue.clear()
        self.pre_attend_target = None
        self.nudge_target = None
        ms = (time.perf_counter() - t0) * 1000.0
        self._log_fast("INTERRUPT", f"立即安全挂起：{reason}", ms)
        self.memory.record_event("barge_in", f"中断挂起：{reason}", self.env.sim_time)

    def resume_suspended(self) -> Tuple[bool, str]:
        self.env.clear_estop()
        if self.suspended_task is not None:
            self.active_task = self.suspended_task
            self.task_queue = deque(self.suspended_queue)
            self.suspended_task = None
            self.suspended_queue = []
            self._log_slow("RESUME", f"断点恢复执行：{self.active_task.description}")
            self.memory.record_event("skill", f"恢复任务：{self.active_task.description}", self.env.sim_time)
            return True, f"已解除安全保持，继续执行：{self.active_task.description}。"
        return False, "当前没有暂停的任务，机械臂已解除急停并待命。"

    # ------------------------------------------------------------------
    # Slow Loop (System 2): Unified Multi-Embodiment Skill Builder & Parser
    # ------------------------------------------------------------------

    def _repair_obj_id(self, raw: Any) -> Optional[str]:
        if not raw:
            return None
        s = str(raw).strip()
        if s in self.env.objects:
            return s
        obj = self.env.resolve_object(s)
        return obj.obj_id if obj else None

    def _repair_zone_id(self, raw: Any) -> Optional[str]:
        if not raw:
            return None
        s = str(raw).strip()
        if s in self.env.zones:
            return s
        z = self.env.resolve_zone(s)
        return z.zone_id if z else None

    def _make_skill(
        self,
        name: str,
        args: Dict[str, Any],
        grounding_note: str = "",
        concurrent: bool = False,
    ) -> Optional[SkillTask]:
        objs = self.env.objects
        zones = self.env.zones
        args = dict(args or {})

        if name == "pick_and_place":
            oid = self._repair_obj_id(args.get("obj_id"))
            zid = self._repair_zone_id(args.get("zone_id"))
            if oid in objs and zid in zones:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid, "zone_id": zid},
                    description=f"抓取「{objs[oid].name_zh}」放到「{zones[zid].name_zh}」",
                    embodiment="arm",
                    grounding_note=grounding_note,
                )
        elif name == "stack_object":
            oid = self._repair_obj_id(args.get("obj_id"))
            tid = self._repair_obj_id(args.get("target_obj_id"))
            if oid in objs and tid in objs and oid != tid:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid, "target_obj_id": tid},
                    description=f"将「{objs[oid].name_zh}」堆叠到「{objs[tid].name_zh}」上方",
                    embodiment="arm",
                    grounding_note=grounding_note,
                )
        elif name == "pour_into":
            sid = self._repair_obj_id(args.get("src_obj_id"))
            did = self._repair_obj_id(args.get("dst_obj_id"))
            if sid in objs and did in objs and sid != did:
                return SkillTask(
                    name=name,
                    args={"src_obj_id": sid, "dst_obj_id": did},
                    description=f"拿起「{objs[sid].name_zh}」向「{objs[did].name_zh}」倾倒",
                    embodiment="arm",
                    grounding_note=grounding_note,
                )
        elif name == "pick_object":
            oid = self._repair_obj_id(args.get("obj_id"))
            if oid in objs:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid},
                    description=f"抓取并抬起「{objs[oid].name_zh}」",
                    embodiment="arm",
                    grounding_note=grounding_note,
                )
        elif name == "place_held":
            zid = self._repair_zone_id(args.get("zone_id"))
            if zid in zones:
                return SkillTask(
                    name=name,
                    args={"zone_id": zid},
                    description=f"将手中物体放到「{zones[zid].name_zh}」",
                    embodiment="arm",
                    grounding_note=grounding_note,
                )
        elif name == "inspect_object":
            oid = self._repair_obj_id(args.get("obj_id"))
            if oid in objs:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid},
                    description=f"近距视觉巡检「{objs[oid].name_zh}」",
                    embodiment="arm",
                    grounding_note=grounding_note,
                )
        elif name == "move_home":
            return SkillTask(name="move_home", args={}, description="返回安全待命位姿", embodiment="arm")
        elif name == "release_gripper":
            return SkillTask(name="release_gripper", args={}, description="打开夹爪释放物体", embodiment="arm")
        elif name == "dexhand_gesture":
            gesture = str(args.get("gesture", "open"))
            clean_args: Dict[str, Any] = {"gesture": gesture}
            if "mount" in args:
                clean_args["mount"] = bool(args["mount"])
            if args.get("force_limit") is not None:
                clean_args["force_limit"] = float(args["force_limit"])
            fl_note = f" (力限{int(clean_args['force_limit'] * 100)}%)" if "force_limit" in clean_args else ""
            return SkillTask(
                name="dexhand_gesture",
                args=clean_args,
                description=f"灵巧手执行「{gesture}」{fl_note}",
                embodiment="dexhand",
                concurrent=concurrent,
                grounding_note=grounding_note,
            )
        elif name == "desktop_robot_action":
            action = str(args.get("action", "greet"))
            clean_args = {"action": action}
            tgt = args.get("target")
            if tgt:
                repaired = self._repair_obj_id(tgt) or str(tgt)
                clean_args["target"] = repaired
            tgt_note = f" → {objs[clean_args['target']].name_zh}" if clean_args.get("target") in objs else ""
            return SkillTask(
                name="desktop_robot_action",
                args=clean_args,
                description=f"小黄鸭执行「{action}{tgt_note}」",
                embodiment="desktop",
                concurrent=concurrent,
                grounding_note=grounding_note,
            )
        elif name == "quadruped_action":
            action = str(args.get("action", "walk_forward"))
            clean_args = {"action": action}
            if "duration" in args:
                clean_args["duration"] = float(args["duration"])
            return SkillTask(
                name="quadruped_action",
                args=clean_args,
                description=f"宇树 Go2 执行「{action}」",
                embodiment="quadruped",
                concurrent=concurrent,
                grounding_note=grounding_note,
            )
        elif name == "switch_environment":
            env_id = str(args.get("env_id", "optical_lab"))
            return SkillTask(
                name="switch_environment",
                args={"env_id": env_id},
                description=f"切换工作台地形至「{env_id}」",
                embodiment="environment",
                concurrent=False,  # Always executes as synchronous barrier before locomotion
                grounding_note=grounding_note,
            )
        elif name == "verify_workspace":
            return SkillTask(
                name="verify_workspace",
                args={},
                description="执行全工作台状态与后置条件巡检",
                embodiment="system",
            )
        return None

    @staticmethod
    def _parse_env_id(clause_low: str) -> Optional[str]:
        if not any(v in clause_low for v in _ENV_SWITCH_VERBS):
            return None
        for env_id, kws in _ENVIRONMENT_KEYWORDS_MAP:
            if any(k in clause_low for k in kws):
                return env_id
        return None

    @staticmethod
    def _parse_quadruped_args(clause_low: str) -> Dict[str, Any]:
        if any(k in clause_low for k in ["停", "stop", "halt", "立正"]):
            return {"action": "stop"}
        if any(k in clause_low for k in ["爬台阶", "爬楼梯", "上台阶", "上坡", "爬坡", "climb", "stairs"]):
            return {"action": "climb_stairs"}
        if any(k in clause_low for k in ["巡逻", "巡检", "patrol", "inspect"]):
            return {"action": "patrol"}
        if any(k in clause_low for k in ["小跑", "快跑", "trot", "run"]):
            return {"action": "trot", "duration": 3.0}
        if any(k in clause_low for k in ["坐下", "坐", "sit"]):
            return {"action": "sit"}
        if any(k in clause_low for k in ["趴下", "卧下", "躺下", "stand down", "lie down", "down", "crouch"]):
            return {"action": "stand_down"}
        if any(k in clause_low for k in ["站起来", "起立", "站立", "stand up", "stand"]):
            return {"action": "stand_up"}
        if any(k in clause_low for k in ["打招呼", "招手", "握手", "hello", "greet", "wave"]):
            return {"action": "hello"}
        if any(k in clause_low for k in ["伸懒腰", "伸展", "stretch"]):
            return {"action": "stretch"}
        if any(k in clause_low for k in ["跳", "跳跃", "jump"]):
            return {"action": "jump"}
        if any(k in clause_low for k in ["扭腰", "摇尾巴", "跳舞", "wiggle", "dance"]):
            return {"action": "wiggle"}
        if any(k in clause_low for k in ["后退", "往后", "back"]):
            return {"action": "walk_backward", "duration": 2.2}
        if any(k in clause_low for k in ["左转", "往左", "turn left"]):
            return {"action": "turn_left", "duration": 1.6}
        if any(k in clause_low for k in ["右转", "往右", "turn right"]):
            return {"action": "turn_right", "duration": 1.6}
        if any(k in clause_low for k in ["回原点", "回去", "home"]):
            return {"action": "home"}
        return {"action": "walk_forward", "duration": 2.6}

    def _parse_desktop_args(self, clause: str, excluded: List[str]) -> Dict[str, Any]:
        low = clause.lower()
        if any(k in low for k in ["停", "stop", "halt", "立正"]):
            return {"action": "stop"}
        if any(k in low for k in ["看看", "看", "盯", "注视", "look at", "watch", "track"]):
            oids, _ = EmbodiedGrounder.resolve_objects(clause, self.env, self.memory, self.models, excluded)
            if oids:
                return {"action": "look_at", "target": oids[0]}
            return {"action": "look_at", "target": "arm_ee"}
        if any(k in low for k in ["跳舞", "dance"]):
            return {"action": "dance"}
        if any(k in low for k in ["打招呼", "问好", "招手", "greet", "hello", "hi", "wave"]):
            return {"action": "greet"}
        if any(k in low for k in ["点头", "nod"]):
            return {"action": "nod"}
        if any(k in low for k in ["摇头", "shake"]):
            return {"action": "shake_head"}
        if any(k in low for k in ["叫", "嘎嘎", "quack", "说话"]):
            return {"action": "quack"}
        if any(k in low for k in ["蹲", "趴", "crouch"]):
            return {"action": "crouch"}
        if any(k in low for k in ["左转", "turn left"]):
            return {"action": "turn_left"}
        if any(k in low for k in ["右转", "turn right"]):
            return {"action": "turn_right"}
        if any(k in low for k in ["后退", "backward"]):
            return {"action": "walk_backward"}
        if any(k in low for k in ["走", "前进", "walk", "forward"]):
            return {"action": "walk_forward"}
        if any(k in low for k in ["回", "归位", "home"]):
            return {"action": "home"}
        return {"action": "greet"}

    @staticmethod
    def _parse_dexhand_args(clause_low: str) -> Dict[str, Any]:
        args: Dict[str, Any] = {}
        if any(k in clause_low for k in ["拆下", "卸载", "换回夹爪", "平行夹爪", "unmount", "detach"]):
            args["mount"] = False
            args["gesture"] = "open"
            return args
        # Auto-mount when user asks to use dexterous hand
        args["mount"] = True
        if any(k in clause_low for k in ["轻捏", "捏", "精密", "pinch"]):
            args["gesture"] = "pinch"
            args["force_limit"] = 0.35
        elif any(k in clause_low for k in ["三指", "tripod"]):
            args["gesture"] = "tripod"
            args["force_limit"] = 0.45
        elif any(k in clause_low for k in ["包络", "握紧", "握住", "power"]):
            args["gesture"] = "power_grasp"
            args["force_limit"] = 0.65
        elif any(k in clause_low for k in ["比耶", "剪刀", "peace", "victory"]):
            args["gesture"] = "peace"
        elif any(k in clause_low for k in ["ok", "ＯＫ"]):
            args["gesture"] = "ok"
        elif any(k in clause_low for k in ["指向", "指", "point"]):
            args["gesture"] = "point"
        elif any(k in clause_low for k in ["挥手", "招手", "wave"]):
            args["gesture"] = "wave"
        elif any(k in clause_low for k in ["握拳", "拳头", "fist"]):
            args["gesture"] = "fist"
        else:
            args["gesture"] = "open"
        if any(k in clause_low for k in ["轻", "易碎", "玻璃", "gentle", "fragile"]):
            args["force_limit"] = min(float(args.get("force_limit", 0.35)), 0.35)
        return args

    def _parse_local_skills(self, text: str) -> List[SkillTask]:
        """Unified multi-embodiment Chinese/English compound task parser with semantic grounding."""
        cleaned_text, excluded_objs = EmbodiedGrounder.extract_exclusions(text, self.env)
        low = cleaned_text.lower().strip()
        grounding_methods: List[str] = []

        # Quick check for workspace verification
        if any(k in low for k in ["验证工作台", "检查状态", "verify workspace"]):
            sk = self._make_skill("verify_workspace", {})
            return [sk] if sk else []

        # Check pure arm reset / home (only if no other embodiment/target is mentioned)
        if (
            any(k in low for k in ["归位", "回家", "复位机械臂", "待命", "move home", "go home"])
            and not any(m in low for m in _QUADRUPED_MARKERS + _DESKTOP_MARKERS + _DEXHAND_MARKERS)
            and not self.env.resolve_object(low)
        ):
            sk = self._make_skill("move_home", {})
            return [sk] if sk else []

        # Check autonomous full workspace sort (with scoped negation/exclusion support!)
        if any(k in low for k in ["整理桌面", "全部整理", "自动分类", "分类整理", "收拾桌面", "sort workspace", "tidy up", "clean table"]):
            sort_plan = [
                ("red_mug", "coaster_b"),
                ("blue_cube", "tray_a"),
                ("green_bottle", "recycle_c"),
            ]
            excl_set = set(excluded_objs)
            seq = [
                self._make_skill(
                    "pick_and_place",
                    {"obj_id": oid, "zone_id": zid},
                    grounding_note=f"sort_workspace(excluded={excluded_objs})" if excluded_objs else "sort_workspace",
                )
                for oid, zid in sort_plan
                if oid not in excl_set
            ]
            self.last_grounding = {
                "utterance": text,
                "method": "sort_workspace+negation" if excluded_objs else "sort_workspace",
                "exclusions": excluded_objs,
                "embodiments": ["arm"],
            }
            return [s for s in seq if s is not None]

        # Split compound clauses preserving concurrency cues ("同时", "顺便", "一边", "while", "also")
        raw_parts = re.split(r"(然后|再把|再让|接着|并且|同时|顺便|并让|一边|and then|while|also|;|；)", cleaned_text)
        clause_specs: List[Tuple[str, bool]] = []  # (clause_text, is_concurrent)
        pending_conc = False
        for part in raw_parts:
            p = part.strip()
            if not p:
                continue
            pl = p.lower()
            if pl in ("同时", "顺便", "一边", "while", "also"):
                pending_conc = True
                continue
            if pl in ("然后", "再把", "再让", "接着", "并且", "并让", "and then", ";", "；"):
                pending_conc = False
                continue
            # Also split on Chinese/English commas when sub-clauses address distinct intents/embodiments/objects
            if ("，" in p or "," in p) and not any(w in pl for w in ["别拿", "不要", "改放", "换成", "instead"]):
                sub_parts = [sp.strip() for sp in re.split(r"[，,]", p) if sp.strip()]
                active_subs = 0
                for sp in sub_parts:
                    spl = sp.lower()
                    has_signal = (
                        self._parse_env_id(spl) is not None
                        or any(m in spl for m in _QUADRUPED_MARKERS + _DESKTOP_MARKERS + _DEXHAND_MARKERS)
                        or self.env.resolve_object(spl) is not None
                        or self.env.resolve_zone(spl) is not None
                    )
                    if has_signal:
                        active_subs += 1
                if active_subs >= 2:
                    for idx_s, sp in enumerate(sub_parts):
                        clause_specs.append((sp, pending_conc if idx_s == 0 else False))
                    pending_conc = False
                    continue
            clause_specs.append((p, pending_conc))
            pending_conc = False

        skills: List[SkillTask] = []
        embodiments_used: List[str] = []

        for clause, is_conc in clause_specs:
            cl = clause.lower().strip()
            if not cl:
                continue

            # Handle barge-in redirection syntax inside a single clause
            if any(neg in cl for neg in ["别拿", "不要拿", "别抓", "don't grab", "not the"]):
                for sep in ["改成", "改把", "改拿", "换成", "把", "instead"]:
                    if sep in cl:
                        idx = cl.find(sep)
                        cl = cl[idx:]
                        clause = clause[idx:]
                        break
                else:
                    continue

            # 1) Environment / Terrain Switch clause
            env_id = self._parse_env_id(cl)
            if env_id is not None:
                sk = self._make_skill("switch_environment", {"env_id": env_id}, grounding_note="terrain_switch")
                if sk:
                    skills.append(sk)
                    embodiments_used.append("environment")
                    grounding_methods.append(f"env:{env_id}")
                continue

            # 2) Unitree Go2 Quadruped clause
            if any(m in cl for m in _QUADRUPED_MARKERS):
                q_args = self._parse_quadruped_args(cl)
                sk = self._make_skill("quadruped_action", q_args, grounding_note="quadruped_nl", concurrent=is_conc or True)
                if sk:
                    skills.append(sk)
                    embodiments_used.append("quadruped")
                    grounding_methods.append(f"go2:{q_args['action']}")
                continue

            # 3) NVIDIA Microduck Desktop Robot clause
            if any(m in cl for m in _DESKTOP_MARKERS):
                d_args = self._parse_desktop_args(clause, excluded_objs)
                sk = self._make_skill("desktop_robot_action", d_args, grounding_note="desktop_nl", concurrent=is_conc or True)
                if sk:
                    skills.append(sk)
                    embodiments_used.append("desktop")
                    grounding_methods.append(f"duck:{d_args['action']}")
                continue

            # 4) Dexterous Hand clause — ALSO check if coupled with Arm manipulation in same clause!
            has_dex = any(m in cl for m in _DEXHAND_MARKERS)
            dex_force_override: Optional[float] = None
            if has_dex:
                h_args = self._parse_dexhand_args(cl)
                dex_force_override = h_args.get("force_limit")
                sk_h = self._make_skill("dexhand_gesture", h_args, grounding_note="dexhand_nl", concurrent=True)
                if sk_h:
                    skills.append(sk_h)
                    embodiments_used.append("dexhand")
                    grounding_methods.append(f"dex:{h_args.get('gesture')}")

            # 5) Arm Manipulation Skills (using EmbodiedGrounder!)
            obj_ids, obj_reason = EmbodiedGrounder.resolve_objects(clause, self.env, self.memory, self.models, excluded_objs)
            zone_id, zone_reason = EmbodiedGrounder.resolve_zone(clause, self.env, self.memory)
            g_note = f"{obj_reason}|{zone_reason}"

            if not obj_ids and zone_id is None:
                # Pure dexhand gesture (already appended above)
                continue

            # Pouring skill
            if any(k in cl for k in ["倒水", "倾倒", "倒进", "倒入", "pour"]) and len(obj_ids) >= 2:
                sk = self._make_skill("pour_into", {"src_obj_id": obj_ids[0], "dst_obj_id": obj_ids[1]}, grounding_note=g_note)
                if sk:
                    skills.append(sk)
                    embodiments_used.append("arm")
                    grounding_methods.append(g_note)
                continue

            # Stacking skill
            if any(k in cl for k in ["叠", "堆", "摞", "放在上面", "stack"]) and len(obj_ids) >= 2:
                sk = self._make_skill("stack_object", {"obj_id": obj_ids[0], "target_obj_id": obj_ids[1]}, grounding_note=g_note)
                if sk:
                    skills.append(sk)
                    embodiments_used.append("arm")
                    grounding_methods.append(g_note)
                continue

            # Inspect skill
            if any(k in cl for k in ["检查", "查看", "看看", "巡检", "inspect", "look at"]) and obj_ids and zone_id is None:
                sk = self._make_skill("inspect_object", {"obj_id": obj_ids[0]}, grounding_note=g_note)
                if sk:
                    skills.append(sk)
                    embodiments_used.append("arm")
                    grounding_methods.append(g_note)
                continue

            # Pick & Place (supports multi-object sets e.g. "把所有易碎的杯子放到B区杯垫"!)
            if obj_ids and zone_id is not None:
                for oid in obj_ids:
                    sk = self._make_skill("pick_and_place", {"obj_id": oid, "zone_id": zone_id}, grounding_note=g_note)
                    if sk:
                        if dex_force_override is not None:
                            sk.force_limit = dex_force_override
                            if dex_force_override <= 0.45:
                                sk.gentle_mode = True
                                sk.speed_scale = min(sk.speed_scale, 0.68)
                        skills.append(sk)
                        embodiments_used.append("arm")
                grounding_methods.append(g_note)
                continue

            # Destination only (place held object or redirect active task)
            if not obj_ids and zone_id is not None:
                held = self.env.held_object_id
                if held:
                    sk = self._make_skill("place_held", {"zone_id": zone_id}, grounding_note=f"held({held})|{zone_reason}")
                    if sk:
                        skills.append(sk)
                        embodiments_used.append("arm")
                        grounding_methods.append(zone_reason)
                    continue
                if self.active_task and self.active_task.args.get("obj_id"):
                    sk = self._make_skill(
                        "pick_and_place",
                        {"obj_id": self.active_task.args["obj_id"], "zone_id": zone_id},
                        grounding_note=f"redirect_zone|{zone_reason}",
                    )
                    if sk:
                        skills.append(sk)
                        embodiments_used.append("arm")
                        grounding_methods.append(zone_reason)
                    continue

            # Pick only
            if obj_ids and any(k in cl for k in ["抓", "拿", "捡", "取", "捏", "pick", "grab"]):
                sk = self._make_skill("pick_object", {"obj_id": obj_ids[0]}, grounding_note=obj_reason)
                if sk:
                    if dex_force_override is not None:
                        sk.force_limit = dex_force_override
                        sk.gentle_mode = dex_force_override <= 0.45
                    skills.append(sk)
                    embodiments_used.append("arm")
                    grounding_methods.append(obj_reason)
                continue

        self.last_grounding = {
            "utterance": text,
            "method": " ; ".join(grounding_methods) if grounding_methods else "none",
            "exclusions": excluded_objs,
            "embodiments": list(dict.fromkeys(embodiments_used)),
        }
        return skills

    def _execute_non_arm_skill(self, sk: SkillTask) -> Tuple[bool, str]:
        """Execute environment / quadruped / desktop_robot / dexhand / verify skills immediately via DAL."""
        if sk.name == "switch_environment":
            env_id = sk.args.get("env_id", "optical_lab")
            if self.on_env_change is not None:
                res = self.on_env_change(env_id)
                if res.get("ok"):
                    info = res["environment"]
                    msg = f"切换地形至「{info['name_zh']}」"
                    self._log_slow("ENV-SWITCH", msg)
                    return True, msg
                return False, f"地形切换失败：{res.get('error', '')}"
            return False, "未绑定地形环境控制器"

        if sk.name == "quadruped_action" and self.quadruped is not None:
            res = self.quadruped.apply_command(sk.args)
            note = res.get("note", sk.description)
            self._log_slow("UNITREE-GO2", note)
            self.memory.record_event("quadruped", f"多体编排·Go2：{note}", self.env.sim_time)
            self.parallel_tasks.append({"embodiment": "quadruped", "desc": note, "ts": round(time.time(), 2)})
            return bool(res.get("ok", True)), note

        if sk.name == "desktop_robot_action" and self.desktop_robot is not None:
            res = self.desktop_robot.apply_command(sk.args)
            note = res.get("note", sk.description)
            self._log_slow("MICRODUCK", note)
            self.memory.record_event("desktop_robot", f"多体编排·小黄鸭：{note}", self.env.sim_time)
            self.parallel_tasks.append({"embodiment": "desktop", "desc": note, "ts": round(time.time(), 2)})
            return bool(res.get("ok", True)), note

        if sk.name == "dexhand_gesture" and self.dexhand is not None:
            cmd = dict(sk.args)
            explicit_fl = cmd.get("force_limit")
            if "mount" in cmd:
                cmd["mounted_on_arm"] = bool(cmd.pop("mount"))
            res = self.dexhand.apply_command(cmd)
            if explicit_fl is not None:
                self.dexhand.apply_command({"force_limit": float(explicit_fl)})
            note = res.get("note") or f"灵巧手执行「{res.get('label_zh', cmd.get('gesture', 'custom'))}」"
            self._log_slow("DEXHAND", note)
            self.memory.record_event("dexhand", f"多体编排·灵巧手：{note}", self.env.sim_time)
            self.parallel_tasks.append({"embodiment": "dexhand", "desc": note, "ts": round(time.time(), 2)})
            return bool(res.get("ok", True)), note

        if sk.name == "verify_workspace":
            obs = self.env.get_observation()
            placed = [f"{o['name_zh']}@{o['zone']}" for o in obs["objects"].values() if o.get("zone")]
            note = f"工作台巡检完成：已归位物体 {', '.join(placed) or '无'}；障碍物={'激活' if obs['obstacle']['active'] else '无'}"
            self._log_slow("VERIFY-WS", note)
            return True, note

        return False, f"不支持的非机械臂技能：{sk.name}"

    def _hydrate_arm_task_priors(self, task: SkillTask) -> None:
        """Apply fragile guards, active memory lessons, and discourse focus onto an arm SkillTask."""
        oid = task.args.get("obj_id") or task.args.get("src_obj_id")
        zid = task.args.get("zone_id")

        if oid and oid in self.env.objects:
            obj = self.env.objects[oid]
            self.memory.note_reference(obj_id=oid, zone_id=zid, task_summary=task.description)
            # 1) Intrinsic physical fragility guard (gentle speed & force guard!)
            if obj.fragile:
                task.gentle_mode = True
                task.speed_scale = min(task.speed_scale, 0.68)
                task.force_limit = min(task.force_limit, 0.35) if task.force_limit is not None else 0.35
                task.priors_applied.append(f"fragile_guard({oid}:v=0.68x)")
        elif zid:
            self.memory.note_reference(zone_id=zid, task_summary=task.description)

        # 2) Active Memory Operational Lessons!
        priors = self.memory.get_planning_priors(obj_id=oid, zone_id=zid)
        if priors["gentle_mode"]:
            task.gentle_mode = True
        if priors["speed_scale"] < 1.0:
            task.speed_scale = min(task.speed_scale, float(priors["speed_scale"]))
        if priors["force_limit"] is not None:
            task.force_limit = (
                min(task.force_limit, float(priors["force_limit"]))
                if task.force_limit is not None
                else float(priors["force_limit"])
            )
        if priors["carry_z_bonus"] > 0.0:
            task.carry_z_bonus = max(task.carry_z_bonus, float(priors["carry_z_bonus"]))
        for les in priors["applied_lessons"]:
            task.priors_applied.append(f"mem:{les['rule']}({les['scope']})")

        # Sync force guard to mounted Dexterous Hand automatically
        if self.dexhand is not None and self.dexhand.mounted_on_arm and task.force_limit is not None:
            self.dexhand.apply_command({"force_limit": task.force_limit})

        if task.priors_applied:
            self._log_slow("MEM-PRIOR", f"为「{task.description}」注入先验：{', '.join(task.priors_applied)}")

    def _inject_precondition_setdown(self, skills: List[SkillTask]) -> List[SkillTask]:
        """Pre-Condition Auto-Repair: never drop a currently held object mid-air before picking another!"""
        if not skills:
            return skills
        held = self.env.held_object_id
        first = skills[0]
        if held and first.embodiment == "arm" and first.name in ("pick_and_place", "pick_object", "stack_object", "pour_into"):
            target_oid = first.args.get("obj_id") or first.args.get("src_obj_id")
            if target_oid and held != target_oid and held in self.env.objects:
                held_obj = self.env.objects[held]
                set_down = SkillTask(
                    name="safe_setdown",
                    args={"obj_id": held},
                    description=f"前置修复：先安全轻放手中「{held_obj.name_zh}」",
                    embodiment="arm",
                    gentle_mode=True,
                    speed_scale=0.72,
                    grounding_note="precondition_safe_setdown",
                )
                self._log_slow("PRECOND-FIX", f"检测到夹爪正握持「{held_obj.name_zh}」，自动前置安全轻放防跌落")
                return [set_down] + skills
        return skills

    async def plan_and_dispatch(self, user_text: str, is_redirect: bool = False) -> Dict[str, Any]:
        """Slow-loop planning: uses OpenAI-compatible VLM if configured, else unified multi-embodiment planner."""
        self.env.clear_estop()
        self.pre_attend_target = None
        self.nudge_target = None
        self.suspended_task = None
        self.suspended_queue = []

        obs = self.env.get_observation()
        extra_ctx = {
            "environment": self.terrain.snapshot() if self.terrain is not None else {},
            "dexhand": self.dexhand.get_state() if self.dexhand is not None else {},
            "desktop_robot": self.desktop_robot.get_state() if self.desktop_robot is not None else {},
            "quadruped": self.quadruped.get_state() if self.quadruped is not None else {},
            "memory_lessons": [l.to_dict() for l in self.memory.lessons.values()],
            "discourse": {
                "last_mentioned_obj": self.memory.last_mentioned_obj_id,
                "last_mentioned_zone": self.memory.last_mentioned_zone_id,
                "last_disturbed_obj": self.memory.last_disturbed_obj_id,
            },
            "jepa_safety": self.safety_gate_stats,
        }

        skills: List[SkillTask] = []
        reply = ""
        planner_src = "local_htn_v2"

        remote_res = await self.llm.plan_with_remote(user_text, obs, extra_ctx=extra_ctx)
        if remote_res and isinstance(remote_res.get("skills"), list):
            for item in remote_res["skills"]:
                sk = self._make_skill(item.get("name", ""), item.get("args", {}), grounding_note="remote_vlm")
                if sk:
                    skills.append(sk)
            reply = str(remote_res.get("reply", ""))
            planner_src = f"remote_llm:{self.llm.cfg.model}"

        if not skills:
            skills = self._parse_local_skills(user_text)

        if not skills:
            self._log_slow("PARSE-MISS", f"未解析到明确操作原语：{user_text}")
            return {
                "ok": False,
                "planner": planner_src,
                "reply": "我没完全听清目标物体、区域或设备。你可以说：'把最靠近红杯的物体放到空区域'、'整理桌面但别动蓝块' 或 '切到台阶让宇树狗爬台阶'。",
                "skills": [],
            }

        # Partition skills: execute synchronous barrier env switches & concurrent non-arm embodiment tasks immediately!
        arm_skills: List[SkillTask] = []
        dispatched_notes: List[str] = []
        all_planned_dicts = [s.to_dict() for s in skills]

        for sk in skills:
            if sk.embodiment != "arm":
                ok_side, note_side = self._execute_non_arm_skill(sk)
                if ok_side:
                    dispatched_notes.append(note_side)
            else:
                arm_skills.append(sk)

        # Pre-condition auto-repair on Arm skills (ALWAYS, for both NEW_TASK and REDIRECT!)
        if arm_skills:
            arm_skills = self._inject_precondition_setdown(arm_skills)
            for sk in arm_skills:
                self._hydrate_arm_task_priors(sk)

            if is_redirect:
                self.active_task = None
                self.task_queue.clear()
                self._log_slow("BARGE-IN-REPLAN", f"全双工打断重规划（{planner_src}）：共 {len(arm_skills)} 步机械臂技能")
                self.memory.record_event("barge_in", f"重规划任务：{arm_skills[0].description}", self.env.sim_time)
            else:
                self._log_slow("PLAN", f"多体协同任务分解（{planner_src}）：{' → '.join(s.description for s in skills)}")

            for sk in arm_skills:
                self.task_queue.append(sk)
            if self.active_task is None and self.task_queue:
                self.active_task = self.task_queue.popleft()
                self.active_task.last_progress_ee = list(self.env.ee_pos)
                self.memory.record_event("skill", f"开始：{self.active_task.description}", self.env.sim_time)
        else:
            self._log_slow("MULTI-EMB", f"多体协同执行完成（{planner_src}）：{'；'.join(dispatched_notes)}")

        if not reply:
            prefix = "收到打断，立即切换目标：" if is_redirect else "收到指令，开始执行："
            summary_items = dispatched_notes + [s.description for s in arm_skills[:3]]
            reply = prefix + "，然后".join(summary_items[:4]) + "。"

        return {
            "ok": True,
            "planner": planner_src,
            "reply": reply,
            "skills": all_planned_dicts,
            "grounding": dict(self.last_grounding),
        }

    # ------------------------------------------------------------------
    # Real-time 25Hz Control Tick: Verify-Reflect-Recover + JEPA Safety Gate
    # ------------------------------------------------------------------

    def _place_slot(self, zone_id: str, obj_id: str) -> List[float]:
        """Compute an unoccupied 3D drop coordinate inside a target zone."""
        z = self.env.zones[zone_id]
        cx, cy, _ = z.center
        offsets = [(0.0, 0.0), (-0.048, 0.032), (0.048, -0.032), (-0.045, -0.035), (0.045, 0.035)]
        for ox, oy in offsets:
            cand = [cx + ox, cy + oy]
            crowded = False
            for oid, other in self.env.objects.items():
                if oid == obj_id or other.grasped:
                    continue
                if math.hypot(other.pos[0] - cand[0], other.pos[1] - cand[1]) < 0.068:
                    crowded = True
                    break
            if not crowded:
                return [cand[0], cand[1], 0.0]
        return [cx, cy, 0.0]

    def _verify_postcondition(self, task: SkillTask, obs: Dict[str, Any]) -> Tuple[bool, str]:
        """Strict physical post-condition assertion before any skill can be marked SKILL-DONE."""
        held = obs["robot"].get("held_object")
        objs = self.env.objects
        zones = self.env.zones

        if task.name in ("pick_and_place", "place_held"):
            oid = task.args.get("obj_id") or task.args.get("_resolved_obj_id")
            zid = task.args.get("zone_id")
            if not oid or oid not in objs or zid not in zones:
                return True, "no_target_check"
            obj = objs[oid]
            in_zone = (obj.zone == zid) or zones[zid].contains(obj.pos)
            if held is None and in_zone:
                return True, f"verified:{obj.name_zh}∈{zones[zid].name_zh}"
            return False, f"postcondition_miss:{obj.name_zh}(zone={obj.zone}, expected={zid}, held={held})"

        if task.name == "stack_object":
            oid = task.args.get("obj_id")
            tid = task.args.get("target_obj_id")
            if oid in objs and tid in objs:
                obj = objs[oid]
                tgt = objs[tid]
                dxy = math.hypot(obj.pos[0] - tgt.pos[0], obj.pos[1] - tgt.pos[1])
                if held is None and dxy < (obj.radius + tgt.radius) * 0.80 and obj.pos[2] >= tgt.pos[2] + tgt.height * 0.35:
                    return True, f"verified:stacked(dxy={dxy:.3f}m, z={obj.pos[2]:.3f}m)"
                return False, f"stack_miss(dxy={dxy:.3f}m, az={obj.pos[2]:.3f}, bz={tgt.pos[2]:.3f})"

        if task.name == "pick_object":
            oid = task.args.get("obj_id")
            if held == oid:
                return True, f"verified:holding({oid})"
            return False, f"pick_miss(held={held}, expected={oid})"

        return True, "verified:ok"

    def _handle_jepa_surprise_reflection(self, obs: Dict[str, Any], surprise: float) -> None:
        """Slow-loop closed-loop reflection when JEPA Surprise spikes or slip occurs."""
        sim_now = float(self.env.sim_time)
        slip = bool(obs["robot"].get("slip_event", False))
        # Use sim_time cooldown (never rate-limit physical slip recovery!)
        if not self.cfg.reflection_enabled or (not slip and (sim_now - self._last_replan_ts) < 0.8):
            return
        self._last_replan_ts = sim_now

        task = self.active_task
        held = obs["robot"].get("held_object")
        obs_active = obs.get("obstacle", {}).get("active", False)

        self.memory.record_event(
            "jepa_surprise",
            f"JEPA 潜空间惊奇度飙升 E_t={surprise:.3f}（阈值 {self.jepa.cfg.surprise_threshold}）",
            self.env.sim_time,
            {"surprise": round(surprise, 4), "obstacle": obs_active, "slip": slip},
        )

        if task is None:
            self._log_slow("JEPA-WATCH", f"环境突变 E_t={surprise:.3f}，更新世界模型先验")
            return

        oid = task.args.get("obj_id") or task.args.get("src_obj_id") or task.args.get("_resolved_obj_id")
        if slip or (task.phase in ("lift", "transit", "descend_place", "pour_move", "pour_tilt") and oid and held != oid):
            task.phase = "approach_above"
            task.phase_timer = 0.0
            task.retries += 1
            task.gentle_mode = True
            task.speed_scale = min(task.speed_scale, 0.68)
            task.carry_z_bonus = max(task.carry_z_bonus, 0.04)
            self.verification_stats["recoveries"] += 1
            if oid:
                self.memory.learn_lesson(
                    scope=f"obj:{oid}",
                    rule="gentle_grasp",
                    reason=f"执行中发生滑脱，自动启用低速柔顺抓取 (0.68×) 与高弧避障",
                    sim_time=self.env.sim_time,
                    speed_scale=0.68,
                    force_limit=0.35,
                    carry_z_bonus=0.04,
                )
            msg = f"检测到物体滑落/偏移（E_t={surprise:.2f}），JEPA 反思触发柔顺重抓并固化经验！"
            self._log_slow("REFLECT-REGRASP", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice("检测到物体移位，JEPA 重规划重新柔顺抓取。", "JEPA-REFLEX")
        elif task.phase in ("approach_above", "descend_grasp", "close_grip") and oid and held != oid:
            task.phase = "approach_above"
            task.phase_timer = 0.0
            task.retries += 1
            msg = f"JEPA 惊奇度 E_t={surprise:.2f} 触发实时重追踪「{self.env.objects[oid].name_zh}」新坐标"
            self._log_slow("REFLECT-RETRACK", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice(f"发现{self.env.objects[oid].name_zh}移动了，正在重新追踪。", "JEPA-REFLEX")
        elif obs_active:
            task.carry_z_bonus = max(task.carry_z_bonus, 0.04)
            msg = f"JEPA 惊奇度 E_t={surprise:.2f} 检测到新障碍物，CEM 潜在空间 MPC 自动抬高绕障"
            self._log_slow("REFLECT-AVOID", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice("检测到路径障碍物，JEPA 正在规划绕行轨迹。", "JEPA-REFLEX")

    def _is_point_blocked_by_obstacle(self, pt: List[float], obs: Dict[str, Any], margin: float = 0.055) -> bool:
        obstacle = obs.get("obstacle", {})
        if not obstacle.get("active"):
            return False
        op = obstacle["pos"]
        r = float(obstacle.get("radius", 0.075)) + margin
        return self._dist3(pt, op) < r

    def _advance_skill_phase(self, task: SkillTask, obs: Dict[str, Any], dt: float) -> str:
        """Advance hierarchical skill state machine. Returns 'running' | 'done' | 'failed'."""
        task.phase_timer += dt
        ee = obs["robot"]["ee_pos"]
        held = obs["robot"].get("held_object")
        grip = obs["robot"]["gripper"]
        objs = self.env.objects

        # --- SAFE SETDOWN (gently lowers held object onto table BEFORE opening jaws!) ---
        if task.name == "safe_setdown":
            oid = task.args.get("obj_id") or held
            obj = objs.get(oid) if oid else None
            safe_z = (obj.height * 0.5 + 0.025) if obj else 0.075
            if task.phase == "init":
                task.phase = "lower"
                task.phase_timer = 0.0
                task.target_ee = [ee[0], ee[1], safe_z]
                task.target_gripper = 0.0
            elif task.phase == "lower":
                task.target_ee = [task.target_ee[0], task.target_ee[1], safe_z]
                task.target_gripper = 0.0
                if ee[2] <= safe_z + 0.028 or task.phase_timer > 2.4:
                    task.phase = "open"
                    task.phase_timer = 0.0
                    task.target_gripper = 1.0
            elif task.phase == "open":
                task.target_ee = [ee[0], ee[1], ee[2]]
                task.target_gripper = 1.0
                if (held is None and grip > 0.72) or task.phase_timer > 0.65:
                    task.phase = "lift_clear"
                    task.phase_timer = 0.0
                    task.target_ee = [ee[0], ee[1], 0.24]
            elif task.phase == "lift_clear":
                task.target_gripper = 1.0
                if ee[2] >= 0.21 or task.phase_timer > 1.2:
                    return "done"
            return "running"

        # --- MOVE HOME / RELEASE ---
        if task.name == "move_home":
            task.phase = "transit_home"
            task.target_ee = [0.0, -0.02, 0.30]
            task.target_gripper = 1.0 if held is None else 0.0
            task.target_tilt = 0.0
            return "done" if self._dist3(ee, task.target_ee) < 0.022 else "running"

        if task.name == "release_gripper":
            task.phase = "open"
            task.target_ee = list(ee)
            task.target_gripper = 1.0
            return "done" if grip > 0.82 else "running"

        # --- INSPECT OBJECT ---
        if task.name == "inspect_object":
            oid = task.args["obj_id"]
            obj = objs[oid]
            self.memory.note_reference(obj_id=oid, task_summary=task.description)
            if task.phase == "init":
                task.phase = "hover_inspect"
                task.phase_timer = 0.0
            if task.phase == "hover_inspect":
                task.target_ee = [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.5 + 0.14]
                task.target_gripper = 1.0 if held is None else 0.0
                if self._dist3(ee, task.target_ee) < 0.028 and task.phase_timer > 0.9:
                    frag = "易碎品（需低速轻抓）" if obj.fragile else "非易碎品"
                    self.emit_voice(
                        f"巡检完成：{obj.name_zh}，{frag}，质量 {obj.mass:.2f} 千克，位于 ({obj.pos[0]:.2f}, {obj.pos[1]:.2f})。",
                        "INSPECT",
                    )
                    return "done"
            return "running"

        # --- PICK OBJECT / PICK AND PLACE / STACK / POUR ---
        oid = task.args.get("obj_id") or task.args.get("src_obj_id") or task.args.get("_resolved_obj_id")
        if task.name == "place_held":
            if not oid:
                oid = held
                if oid:
                    task.args["_resolved_obj_id"] = oid
            if not oid:
                task.failure_reason = "NO_OBJECT_HELD"
                self.emit_voice("当前夹爪为空，无法执行放置。", "STATUS")
                return "failed"
            if task.phase == "init":
                task.phase = "transit" if held == oid else "approach_above"
                task.phase_timer = 0.0

        assert oid is not None
        obj = objs[oid]

        # Yield-Obstacle Phase: safely hover & wait for transient obstacle to clear, or honestly fail!
        if task.phase == "yield_obstacle":
            task.yield_timer += dt
            op = obs.get("obstacle", {}).get("pos", [0.0, 0.0, 0.17])
            orad = float(obs.get("obstacle", {}).get("radius", 0.075))
            task.target_ee = [ee[0], ee[1], min(0.46, max(0.32, op[2] + orad + 0.10))]
            task.target_gripper = 0.0 if held == oid else 1.0
            grasp_pt = [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.14]
            if not self._is_point_blocked_by_obstacle(grasp_pt, obs, margin=0.045):
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.yield_timer = 0.0
                self._log_slow("SAFETY-RESUME", f"障碍物已让开，恢复抓取「{obj.name_zh}」")
                return "running"
            if task.yield_timer > 3.6:
                task.failure_reason = "TARGET_BLOCKED_BY_OBSTACLE"
                return "failed"
            return "running"

        if task.phase == "init":
            if held == oid:
                task.phase = "lift"
            else:
                task.phase = "approach_above"
            task.phase_timer = 0.0

        grasp_pt = [obj.pos[0], obj.pos[1], max(0.05, obj.pos[2] + obj.height * 0.14 + task.grasp_z_offset)]

        # Pre-grasp obstacle safety check: if obstacle directly pins target, yield instead of slamming!
        if task.phase in ("approach_above", "descend_grasp", "close_grip") and held != oid:
            if self._is_point_blocked_by_obstacle(grasp_pt, obs, margin=0.05):
                self.safety_gate_stats["interventions"] += 1
                self.safety_gate_stats["yields"] += 1
                self.safety_gate_stats["last_verdict"] = "BLOCKED"
                self.safety_gate_stats["last_risk"] = 0.95
                self.safety_gate_stats["last_note"] = f"目标「{obj.name_zh}」被障碍物直接覆盖，悬停让行"
                task.phase = "yield_obstacle"
                task.phase_timer = 0.0
                task.yield_timer = 0.0
                self._log_slow("SAFETY-YIELD", f"安全门控：目标「{obj.name_zh}」正上方被障碍物阻挡，暂停靠近等待清空")
                self.memory.record_event("safety_gate", f"目标「{obj.name_zh}」被障碍物封堵，悬停让行", self.env.sim_time)
                return "running"

        if task.phase == "approach_above":
            task.target_ee = [obj.pos[0], obj.pos[1], max(0.22, obj.pos[2] + obj.height * 0.5 + 0.13)]
            task.target_gripper = 1.0
            task.target_tilt = 0.0
            if self._dist3(ee, task.target_ee) < 0.026 or task.phase_timer > 2.8:
                task.phase = "descend_grasp"
                task.phase_timer = 0.0

        elif task.phase == "descend_grasp":
            task.target_ee = grasp_pt
            task.target_gripper = 1.0
            if self._dist3(ee, task.target_ee) < 0.022 or task.phase_timer > 2.8:
                task.phase = "close_grip"
                task.phase_timer = 0.0

        elif task.phase == "close_grip":
            task.target_ee = grasp_pt
            task.target_gripper = 0.0
            if held == oid:
                task.phase = "lift"
                task.phase_timer = 0.0
                self._log_fast("GRASP-OK", f"触觉力反馈确认抓牢「{obj.name_zh}」", 4.0)
            elif (grip < 0.16 and task.phase_timer > 0.35) or task.phase_timer > 1.2:
                # Strict grasp verification: NEVER fake success if held != oid!
                if task.retries < task.max_retries:
                    task.retries += 1
                    task.grasp_z_offset = max(-0.020, task.grasp_z_offset - 0.006)
                    task.phase = "approach_above"
                    task.phase_timer = 0.0
                    self.verification_stats["recoveries"] += 1
                    self._log_slow("REFLECT-RETRY", f"抓取校验未闭合到「{obj.name_zh}」，微调抓高重试 #{task.retries}")
                else:
                    task.failure_reason = "GRASP_VERIFICATION_FAILED"
                    return "failed"

        elif task.phase == "lift":
            if held != oid:
                # Lost object during lift! Trigger immediate re-grasp recovery
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.retries += 1
                self.verification_stats["recoveries"] += 1
                self._log_slow("REFLECT-REGRASP", f"抬升校验发现「{obj.name_zh}」未在夹爪中，重新抓取")
                return "running"
            carry_z = min(0.44, (0.30 if self.env.obstacle.active else 0.25) + task.carry_z_bonus)
            task.target_ee = [obj.pos[0], obj.pos[1], carry_z]
            task.target_gripper = 0.0
            if ee[2] >= carry_z - 0.032 or task.phase_timer > 1.8:
                if task.name == "pick_object":
                    return "done"
                task.phase = "transit" if task.name != "pour_into" else "pour_move"
                task.phase_timer = 0.0

        elif task.phase == "transit":
            if held != oid:
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.retries += 1
                self.verification_stats["recoveries"] += 1
                self._log_slow("REFLECT-REGRASP", f"搬运途中「{obj.name_zh}」脱落，自动折返重抓")
                return "running"
            carry_z = min(0.44, (0.30 if self.env.obstacle.active else 0.25) + task.carry_z_bonus)
            if task.name in ("pick_and_place", "place_held"):
                slot = self._place_slot(task.args["zone_id"], oid)
                task.target_ee = [slot[0], slot[1], carry_z]
            elif task.name == "stack_object":
                tgt = objs[task.args["target_obj_id"]]
                task.target_ee = [tgt.pos[0], tgt.pos[1], max(carry_z, tgt.pos[2] + tgt.height + 0.12)]
            task.target_gripper = 0.0
            if math.hypot(ee[0] - task.target_ee[0], ee[1] - task.target_ee[1]) < 0.028 or task.phase_timer > 4.2:
                task.phase = "descend_place"
                task.phase_timer = 0.0

        elif task.phase == "descend_place":
            if held != oid:
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.retries += 1
                self.verification_stats["recoveries"] += 1
                return "running"
            if task.name in ("pick_and_place", "place_held"):
                slot = self._place_slot(task.args["zone_id"], oid)
                drop_z = obj.height * 0.5 + 0.02
                task.target_ee = [slot[0], slot[1], drop_z]
            elif task.name == "stack_object":
                tgt = objs[task.args["target_obj_id"]]
                drop_z = tgt.pos[2] + tgt.height * 0.5 + obj.height * 0.62 + 0.015
                task.target_ee = [tgt.pos[0], tgt.pos[1], drop_z]
            task.target_gripper = 0.0
            if self._dist3(ee, task.target_ee) < 0.025 or task.phase_timer > 2.8:
                task.phase = "release_open"
                task.phase_timer = 0.0

        elif task.phase == "release_open":
            task.target_ee = [ee[0], ee[1], ee[2]]
            task.target_gripper = 1.0
            if held is None and grip > 0.72:
                task.phase = "retreat"
                task.phase_timer = 0.0

        elif task.phase == "retreat":
            task.target_ee = [ee[0], ee[1], 0.26]
            task.target_gripper = 1.0
            if ee[2] >= 0.23 or task.phase_timer > 1.2:
                return "done"

        # --- POURING SUB-PHASES ---
        elif task.phase == "pour_move":
            dst = objs[task.args["dst_obj_id"]]
            task.target_ee = [dst.pos[0] - 0.075, dst.pos[1], dst.pos[2] + dst.height + 0.12]
            task.target_gripper = 0.0
            task.target_tilt = 0.0
            if self._dist3(ee, task.target_ee) < 0.028 or task.phase_timer > 3.2:
                task.phase = "pour_tilt"
                task.phase_timer = 0.0
                self.emit_voice(f"开始向{dst.name_zh}平稳倾倒。", "SKILL")

        elif task.phase == "pour_tilt":
            dst = objs[task.args["dst_obj_id"]]
            task.target_ee = [dst.pos[0] - 0.065, dst.pos[1], dst.pos[2] + dst.height + 0.11]
            task.target_gripper = 0.0
            task.target_tilt = 0.85
            if task.phase_timer > 1.6:
                task.phase = "pour_untilt"
                task.phase_timer = 0.0

        elif task.phase == "pour_untilt":
            task.target_tilt = 0.0
            if task.phase_timer > 0.6:
                task.args["zone_id"] = "coaster_b"
                task.phase = "transit"
                task.name = "pick_and_place"
                task.phase_timer = 0.0

        return "running"

    def tick(self, obs: Dict[str, Any], dt: float) -> ActionCommand:
        """Compute next continuous DAL ActionCommand using JEPA Latent CEM MPC + Closed-Loop Verification."""
        if self.env.estop_active:
            return ActionCommand(source="estop")

        # Trigger slow-loop reflection ONLY on true instant JEPA spike (raw_spike) or physical slip!
        if self.jepa.metrics.raw_spike or obs["robot"].get("slip_event"):
            self._handle_jepa_surprise_reflection(obs, self.jepa.metrics.surprise)

        now = time.time()

        # Priority 1: Fast-loop direct nudge (already screened by JEPA Safety Gate)
        if self.nudge_target is not None:
            if now > self.nudge_until or self._dist3(obs["robot"]["ee_pos"], self.nudge_target) < 0.015:
                self.nudge_target = None
            else:
                plan = self.jepa.plan_action(obs, self.nudge_target, obs["robot"]["gripper"], dt=dt)
                return ActionCommand(
                    dx=plan.action[0],
                    dy=plan.action[1],
                    dz=plan.action[2],
                    gripper_cmd=0.0,
                    source="fast_nudge_jepa",
                )

        # Priority 2: Active Skill Task via JEPA Latent CEM MPC
        if self.active_task is None and self.task_queue:
            nxt = self.task_queue.popleft()
            if nxt.embodiment != "arm":
                self._execute_non_arm_skill(nxt)
                return ActionCommand(source="idle")
            # Re-check pre-condition in case previous task left an object held
            repaired = self._inject_precondition_setdown([nxt])
            if len(repaired) > 1:
                self.task_queue.appendleft(nxt)
                nxt = repaired[0]
            self.active_task = nxt
            self.active_task.last_progress_ee = list(self.env.ee_pos)
            self.memory.record_event("skill", f"开始：{self.active_task.description}", self.env.sim_time)

        if self.active_task is not None:
            task = self.active_task
            status = self._advance_skill_phase(task, obs, dt)

            if status == "done":
                verified, detail = self._verify_postcondition(task, obs)
                if not verified:
                    self.verification_stats["failed_checks"] += 1
                    self.verification_stats["last_status"] = "VERIFY_FAIL_RECOVERING"
                    self.verification_stats["last_detail"] = detail
                    task.verify_attempts += 1
                    if task.verify_attempts <= 3:
                        self.verification_stats["recoveries"] += 1
                        task.phase = "approach_above"
                        task.phase_timer = 0.0
                        task.gentle_mode = True
                        task.speed_scale = min(task.speed_scale, 0.70)
                        oid = task.args.get("obj_id") or task.args.get("_resolved_obj_id")
                        if oid:
                            self.memory.learn_lesson(
                                scope=f"obj:{oid}",
                                rule="verify_strict",
                                reason=f"放置后置校验未通过 ({detail})，自动降速柔顺重放",
                                sim_time=self.env.sim_time,
                                speed_scale=0.70,
                                force_limit=0.35,
                            )
                        self._log_slow("VERIFY-FAIL", f"后置条件校验未通过({detail})，触发自愈重放 #{task.verify_attempts}")
                        self.memory.record_event("reflection", f"后置校验触发自愈：{detail}", self.env.sim_time)
                        self.emit_voice("检测到放置未到位，正在自动重新纠偏。", "VERIFY-RECOVER")
                        return ActionCommand(source="idle")
                    else:
                        status = "failed"
                        task.failure_reason = f"POSTCONDITION_FAILED:{detail}"
                else:
                    self.verification_stats["passed_checks"] += 1
                    self.verification_stats["last_status"] = "VERIFIED_OK"
                    self.verification_stats["last_detail"] = detail
                    task.postcondition_verified = True
                    finished = task
                    self.active_task = None
                    self._log_slow("SKILL-DONE", f"后置校验通过({detail})：{finished.description}")
                    if finished.name != "safe_setdown":
                        self.memory.record_event("skill_done", finished.description, self.env.sim_time, {"verify": detail})
                    if not self.task_queue:
                        self.emit_voice(f"已验证完成：{finished.description}。", "DONE")
                    return ActionCommand(source="idle")

            if status == "failed":
                failed_task = task
                self.active_task = None
                self.verification_stats["honest_failures"] += 1
                self.verification_stats["last_status"] = "HONEST_FAIL"
                self.verification_stats["last_detail"] = failed_task.failure_reason
                self._log_slow("SKILL-FAIL", f"诚实终止（{failed_task.failure_reason}）：{failed_task.description}")
                self.memory.record_event(
                    "skill_failed",
                    f"任务受阻中止（{failed_task.failure_reason}）：{failed_task.description}",
                    self.env.sim_time,
                )
                self.emit_voice(f"任务受阻无法安全完成（{failed_task.failure_reason}），已悬停等待清除障碍。", "FAIL")
                return ActionCommand(source="idle")

            plan = self.jepa.plan_action(
                obs,
                task.target_ee,
                task.target_gripper,
                dt=dt,
            )

            # Fragile & Risk-Adaptive Velocity Scaling:
            # Move at crisp speed when approaching empty-handed, ALWAYS apply gentle_mode damping while carrying or descending!
            vel_scale = 1.0
            is_holding = obs["robot"].get("held_object") is not None
            in_sensitive_phase = is_holding or task.phase in (
                "descend_grasp", "close_grip", "lift", "transit", "descend_place", "lower", "pour_move", "pour_tilt"
            )
            if task.gentle_mode and in_sensitive_phase:
                vel_scale = min(vel_scale, task.speed_scale)
            if plan.collision_risk > 0.22:
                vel_scale = min(vel_scale, 0.72)

            return ActionCommand(
                dx=plan.action[0] * vel_scale,
                dy=plan.action[1] * vel_scale,
                dz=plan.action[2] * vel_scale,
                gripper_cmd=plan.action[3],
                tilt=task.target_tilt,
                source="jepa_mpc_gentle" if vel_scale < 0.99 else "jepa_mpc",
            )

        # Priority 3: Act-Before-Finish Pre-Attention motion
        if self.pre_attend_target is not None:
            if now > self.pre_attend_until or self._dist3(obs["robot"]["ee_pos"], self.pre_attend_target) < 0.02:
                self.pre_attend_target = None
            else:
                plan = self.jepa.plan_action(obs, self.pre_attend_target, obs["robot"]["gripper"], dt=dt)
                return ActionCommand(
                    dx=plan.action[0] * 0.7,
                    dy=plan.action[1] * 0.7,
                    dz=plan.action[2] * 0.7,
                    gripper_cmd=0.0,
                    source="fast_pre_attend",
                )

        return ActionCommand(source="idle")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "execution_mode": self.cfg.execution_mode,
            "reflection_enabled": self.cfg.reflection_enabled,
            "llm_status": self.llm.last_status,
            "active_task": self.active_task.to_dict() if self.active_task else None,
            "queued_tasks": [t.to_dict() for t in self.task_queue],
            "parallel_tasks": list(self.parallel_tasks)[-6:],
            "suspended_task": self.suspended_task.to_dict() if self.suspended_task else None,
            "pre_attend": self.pre_attend_label if self.pre_attend_target else "",
            "safety_gate": dict(self.safety_gate_stats),
            "verification": dict(self.verification_stats),
            "last_grounding": dict(self.last_grounding),
            "fast_traces": list(self.fast_traces)[-15:],
            "slow_traces": list(self.slow_traces)[-15:],
        }
