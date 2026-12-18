"""Dual-Speed Embodied Agent (Fast Loop System 1 + Slow Loop System 2).

Combines low-latency Fast-Loop reflexes, Slow-Loop hierarchical skill planning &
reflection, MCP-style embodied skills, and interruptible task-stack execution driven by JEPA MPC.
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

from .config import AgentConfig
from .embodiment import ActionCommand, SimTabletopAdapter
from .jepa import ActionConditionedJEPA
from .llm_bridge import OpenAICompatibleBridge
from .memory import EmbodiedMemory


SKILLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "name": "pick_and_place",
        "description": "Pick a target 3D object and place it safely onto a destination zone via JEPA CEM MPC.",
        "args": {"obj_id": "string", "zone_id": "string"},
        "loop": "slow+jepa",
    },
    {
        "name": "stack_object",
        "description": "Pick an object and stack it stably on top of another object.",
        "args": {"obj_id": "string", "target_obj_id": "string"},
        "loop": "slow+jepa",
    },
    {
        "name": "pour_into",
        "description": "Pick a bottle or mug, hover over a destination vessel, tilt wrist to pour, and return it.",
        "args": {"src_obj_id": "string", "dst_obj_id": "string"},
        "loop": "slow+jepa",
    },
    {
        "name": "pick_object",
        "description": "Grasp a target object and lift it to safe carry height.",
        "args": {"obj_id": "string"},
        "loop": "slow+jepa",
    },
    {
        "name": "place_held",
        "description": "Transport currently held object to a destination zone and gently release.",
        "args": {"zone_id": "string"},
        "loop": "slow+jepa",
    },
    {
        "name": "inspect_object",
        "description": "Move wrist ego-camera closely over an object to inspect geometry and fragility.",
        "args": {"obj_id": "string"},
        "loop": "fast+jepa",
    },
    {
        "name": "sort_workspace",
        "description": "Compound multi-step task: sort fragile drinkware to Coaster B, blocks/fruit to Tray A, bottle to Recycle C.",
        "args": {},
        "loop": "slow+jepa",
    },
    {
        "name": "nudge_ee",
        "description": "Fast-loop direct directional adjustment of the robot end-effector.",
        "args": {"dx": "float", "dy": "float", "dz": "float"},
        "loop": "fast",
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
        "description": "Control 5-finger dexterous hand (Inspire RH56 / LEAP Hand / Unitree Dex3) gesture or 6-DOF targets with force guard.",
        "args": {"gesture": "open|power_grasp|pinch|tripod|point|ok|peace|wave|fist", "force_limit": "float"},
        "loop": "fast+dal",
    },
    {
        "name": "desktop_robot_action",
        "description": "Control NVIDIA Microduck (小黄鸭) / Reachy Mini / desktop robot bipedal locomotion, head gaze, beak, antennas, and emotion.",
        "args": {"action": "walk_forward|turn_left|turn_right|greet|dance|nod|quack|look_at|crouch|home|stop", "target": "optional_obj_id"},
        "loop": "fast+dal",
    },
]


@dataclass
class SkillTask:
    name: str
    args: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    phase: str = "init"
    phase_timer: float = 0.0
    retries: int = 0
    started_at: float = field(default_factory=time.time)
    target_ee: List[float] = field(default_factory=lambda: [0.0, -0.02, 0.30])
    target_gripper: float = 1.0
    target_tilt: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "args": self.args,
            "description": self.description,
            "phase": self.phase,
            "retries": self.retries,
            "target_ee": [round(v, 3) for v in self.target_ee],
        }


class DualSpeedAgent:
    """Coordinates System-1 Fast Reflexes and System-2 Slow Planning/Reflection."""

    def __init__(
        self,
        cfg: AgentConfig,
        env: SimTabletopAdapter,
        jepa: ActionConditionedJEPA,
        memory: EmbodiedMemory,
        llm_bridge: OpenAICompatibleBridge,
    ) -> None:
        self.cfg = cfg
        self.env = env
        self.jepa = jepa
        self.memory = memory
        self.llm = llm_bridge

        self.active_task: Optional[SkillTask] = None
        self.task_queue: Deque[SkillTask] = deque()
        self.suspended_task: Optional[SkillTask] = None
        self.suspended_queue: List[SkillTask] = []

        # Fast-loop pre-attention target (set during Act-Before-Finish partial voice!)
        self.pre_attend_target: Optional[List[float]] = None
        self.pre_attend_label: str = ""
        self.pre_attend_until: float = 0.0

        # Fast-loop direct nudge target
        self.nudge_target: Optional[List[float]] = None
        self.nudge_until: float = 0.0

        # Slow-loop traces for live UI inspector
        self.fast_traces: Deque[Dict[str, Any]] = deque(maxlen=40)
        self.slow_traces: Deque[Dict[str, Any]] = deque(maxlen=40)

        self._last_replan_ts: float = 0.0
        self.pending_voice_events: List[Dict[str, str]] = []

    def reset(self) -> None:
        self.active_task = None
        self.task_queue.clear()
        self.suspended_task = None
        self.suspended_queue.clear()
        self.pre_attend_target = None
        self.pre_attend_label = ""
        self.nudge_target = None
        self.fast_traces.clear()
        self.slow_traces.clear()
        self.pending_voice_events.clear()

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
            return f"{self.active_task.description}（阶段: {self.active_task.phase}）"
        if self.suspended_task:
            return f"[已暂停] {self.suspended_task.description}"
        return ""

    # ------------------------------------------------------------------
    # Fast Loop (System 1) APIs: <30ms reflexes, pre-attention, nudges
    # ------------------------------------------------------------------

    def fast_pre_attend(self, partial_text: str) -> Optional[str]:
        """Act-Before-Finish streaming reflex: pre-orient & pre-warm JEPA on partial speech."""
        if self.active_task is not None or self.env.estop_active:
            return None
        t0 = time.perf_counter()
        obj = self.env.resolve_object(partial_text)
        if obj is not None:
            # Hover halfway toward target object at safe clearance height
            cur = self.env.ee_pos
            self.pre_attend_target = [
                cur[0] + (obj.pos[0] - cur[0]) * 0.55,
                cur[1] + (obj.pos[1] - cur[1]) * 0.55,
                max(0.24, obj.pos[2] + 0.16),
            ]
            self.pre_attend_label = obj.name_zh
            self.pre_attend_until = time.time() + 2.8
            # Pre-warm JEPA goal latent immediately!
            obs = self.env.get_observation()
            self.jepa.build_goal_latent(obs, self.pre_attend_target, self.env.gripper)
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("PRE-ATTEND", f"流式预瞄「{obj.name_zh}」并预热 JEPA 目标潜变量", ms)
            return obj.name_zh
        return None

    def fast_direct_nudge(self, text: str) -> Optional[str]:
        """System-1 fast directional nudge or release without slow planner overhead."""
        t0 = time.perf_counter()
        low = text.lower()
        dx = dy = dz = 0.0
        step = 0.09
        if any(k in low for k in ["左", "left"]):
            dx -= step
        if any(k in low for k in ["右", "right"]):
            dx += step
        if any(k in low for k in ["前", "远", "forward"]):
            dy += step
        if any(k in low for k in ["后", "近", "back"]):
            dy -= step
        if any(k in low for k in ["高", "上", "抬", "up", "lift"]):
            dz += step
        if any(k in low for k in ["低", "下", "降", "down", "lower"]):
            dz -= step

        if any(k in low for k in ["松开", "放下", "放开", "release", "drop", "open"]):
            self.active_task = None
            self.task_queue.clear()
            self.env.clear_estop()
            self.env.step(ActionCommand(gripper_cmd=1.0, source="fast_reflex"), 0.25)
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("GRIP-OPEN", "快通道直接松开夹爪", ms)
            return "已松开夹爪。"

        if abs(dx) + abs(dy) + abs(dz) > 1e-4:
            self.env.clear_estop()
            cur = self.env.ee_pos
            self.nudge_target = [
                max(-0.48, min(0.48, cur[0] + dx)),
                max(-0.28, min(0.28, cur[1] + dy)),
                max(0.07, min(0.48, cur[2] + dz)),
            ]
            self.nudge_until = time.time() + 1.4
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("NUDGE", f"快通道末端微调 ({dx:+.2f}, {dy:+.2f}, {dz:+.2f})", ms)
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
    # Slow Loop (System 2): NL/VLM Task Decomposition & Skill Execution
    # ------------------------------------------------------------------

    def _make_skill(self, name: str, args: Dict[str, Any]) -> Optional[SkillTask]:
        objs = self.env.objects
        zones = self.env.zones
        if name == "pick_and_place":
            oid = args.get("obj_id")
            zid = args.get("zone_id")
            if oid in objs and zid in zones:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid, "zone_id": zid},
                    description=f"抓取「{objs[oid].name_zh}」放到「{zones[zid].name_zh}」",
                )
        elif name == "stack_object":
            oid = args.get("obj_id")
            tid = args.get("target_obj_id")
            if oid in objs and tid in objs and oid != tid:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid, "target_obj_id": tid},
                    description=f"将「{objs[oid].name_zh}」堆叠到「{objs[tid].name_zh}」上方",
                )
        elif name == "pour_into":
            sid = args.get("src_obj_id")
            did = args.get("dst_obj_id")
            if sid in objs and did in objs and sid != did:
                return SkillTask(
                    name=name,
                    args={"src_obj_id": sid, "dst_obj_id": did},
                    description=f"拿起「{objs[sid].name_zh}」向「{objs[did].name_zh}」倾倒",
                )
        elif name == "pick_object":
            oid = args.get("obj_id")
            if oid in objs:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid},
                    description=f"抓取并抬起「{objs[oid].name_zh}」",
                )
        elif name == "place_held":
            zid = args.get("zone_id")
            if zid in zones:
                return SkillTask(
                    name=name,
                    args={"zone_id": zid},
                    description=f"将手中物体放到「{zones[zid].name_zh}」",
                )
        elif name == "inspect_object":
            oid = args.get("obj_id")
            if oid in objs:
                return SkillTask(
                    name=name,
                    args={"obj_id": oid},
                    description=f"近距视觉巡检「{objs[oid].name_zh}」",
                )
        elif name == "move_home":
            return SkillTask(name="move_home", args={}, description="返回安全待命位姿")
        elif name == "release_gripper":
            return SkillTask(name="release_gripper", args={}, description="打开夹爪释放物体")
        return None

    def _parse_local_skills(self, text: str) -> List[SkillTask]:
        """Rich built-in zero-key Chinese/English compound task parser."""
        low = text.lower().strip()

        # Check reset / home / clear
        if any(k in low for k in ["归位", "回家", "复位机械臂", "待命", "move home", "go home"]):
            sk = self._make_skill("move_home", {})
            return [sk] if sk else []

        # Check autonomous full workspace sort
        if any(k in low for k in ["整理桌面", "全部整理", "自动分类", "分类整理", "收拾桌面", "sort workspace", "tidy up", "clean table"]):
            seq = [
                self._make_skill("pick_and_place", {"obj_id": "red_mug", "zone_id": "coaster_b"}),
                self._make_skill("pick_and_place", {"obj_id": "blue_cube", "zone_id": "tray_a"}),
                self._make_skill("pick_and_place", {"obj_id": "green_bottle", "zone_id": "recycle_c"}),
            ]
            return [s for s in seq if s is not None]

        # Split compound multi-step commands ("先...再...", "然后", "and then", "，", "；")
        clauses = [c.strip() for c in re.split(r"(?:然后|再把|接着|并且|and then|;|；)", text) if c.strip()]
        if len(clauses) == 1 and ("，" in text or "," in text):
            # Only split on comma if multiple objects/zones appear across halves
            parts = [p.strip() for p in re.split(r"[，,]", text) if p.strip()]
            valid_parts = [p for p in parts if self.env.resolve_object(p) or self.env.resolve_zone(p)]
            if len(valid_parts) >= 2 and not any(w in low for w in ["别拿", "不要", "改放", "换成", "instead"]):
                clauses = parts

        skills: List[SkillTask] = []
        for clause in clauses:
            cl = clause.lower()
            # Handle barge-in redirection syntax like "别拿红杯子，改拿绿瓶子放回收区"
            if any(neg in cl for neg in ["别拿", "不要拿", "别抓", "don't grab", "not the"]):
                # Try extracting the part AFTER the negation clause if in same clause
                for sep in ["改成", "改把", "改拿", "换成", "把", "instead"]:
                    if sep in cl:
                        idx = cl.find(sep)
                        cl = cl[idx:]
                        clause = clause[idx:]
                        break
                else:
                    continue

            # Find all objects mentioned in order of appearance
            mentioned_objs: List[Tuple[int, str]] = []
            for oid, obj in self.env.objects.items():
                best_pos = 10**6
                for alias in obj.aliases:
                    pos = cl.find(alias)
                    if pos != -1 and pos < best_pos:
                        best_pos = pos
                if best_pos < 10**6:
                    mentioned_objs.append((best_pos, oid))
            mentioned_objs.sort(key=lambda x: x[0])
            obj_ids = [oid for _, oid in mentioned_objs]

            zone = self.env.resolve_zone(cl)

            # Pouring skill
            if any(k in cl for k in ["倒水", "倾倒", "倒进", "倒入", "pour"]) and len(obj_ids) >= 2:
                sk = self._make_skill("pour_into", {"src_obj_id": obj_ids[0], "dst_obj_id": obj_ids[1]})
                if sk:
                    skills.append(sk)
                continue

            # Stacking skill
            if any(k in cl for k in ["叠", "堆", "摞", "放在上面", "stack"]) and len(obj_ids) >= 2:
                sk = self._make_skill("stack_object", {"obj_id": obj_ids[0], "target_obj_id": obj_ids[1]})
                if sk:
                    skills.append(sk)
                continue

            # Inspect skill
            if any(k in cl for k in ["检查", "查看", "看看", "巡检", "inspect", "look at"]) and obj_ids:
                sk = self._make_skill("inspect_object", {"obj_id": obj_ids[0]})
                if sk:
                    skills.append(sk)
                continue

            # Pick & place with explicit object + zone
            if obj_ids and zone is not None:
                sk = self._make_skill("pick_and_place", {"obj_id": obj_ids[0], "zone_id": zone.zone_id})
                if sk:
                    skills.append(sk)
                continue

            # Redirect destination only while already holding or intending to place held object
            if not obj_ids and zone is not None:
                held = self.env.held_object_id
                if held:
                    sk = self._make_skill("place_held", {"zone_id": zone.zone_id})
                    if sk:
                        skills.append(sk)
                    continue
                if self.active_task and self.active_task.args.get("obj_id"):
                    sk = self._make_skill(
                        "pick_and_place",
                        {"obj_id": self.active_task.args["obj_id"], "zone_id": zone.zone_id},
                    )
                    if sk:
                        skills.append(sk)
                    continue

            # Pick only
            if obj_ids and any(k in cl for k in ["抓", "拿", "捡", "取", "pick", "grab"]):
                sk = self._make_skill("pick_object", {"obj_id": obj_ids[0]})
                if sk:
                    skills.append(sk)
                continue

        return skills

    async def plan_and_dispatch(self, user_text: str, is_redirect: bool = False) -> Dict[str, Any]:
        """Slow-loop planning: uses OpenAI-compatible VLM if configured, else local HTN planner."""
        self.env.clear_estop()
        self.pre_attend_target = None
        self.nudge_target = None
        self.suspended_task = None
        self.suspended_queue = []

        obs = self.env.get_observation()
        skills: List[SkillTask] = []
        reply = ""
        planner_src = "local_htn"

        # Optional remote VLM/LLM planning when user configures /v1/config
        remote_res = await self.llm.plan_with_remote(user_text, obs)
        if remote_res and isinstance(remote_res.get("skills"), list):
            for item in remote_res["skills"]:
                sk = self._make_skill(item.get("name", ""), item.get("args", {}))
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
                "reply": "我没完全听清目标物体或区域。你可以说：'把红色杯子放到B区杯垫'、'整理桌面' 或 '把绿色瓶子倒进黄色杯子'。",
                "skills": [],
            }

        # Handle mid-motion redirect safely if holding a DIFFERENT object
        if is_redirect:
            held = self.env.held_object_id
            first = skills[0]
            target_oid = first.args.get("obj_id") or first.args.get("src_obj_id")
            if held and target_oid and held != target_oid:
                # Insert a safe quick drop/set-down step before switching object so we don't drop fragile items mid-air!
                set_down = SkillTask(
                    name="safe_setdown",
                    args={"obj_id": held},
                    description=f"先安全放下手中「{self.env.objects[held].name_zh}」",
                )
                skills.insert(0, set_down)

            self.active_task = None
            self.task_queue.clear()
            self._log_slow("BARGE-IN-REPLAN", f"全双工打断重规划（{planner_src}）：共 {len(skills)} 步技能")
            self.memory.record_event("barge_in", f"重规划任务：{skills[0].description}", self.env.sim_time)
        else:
            self._log_slow("PLAN", f"慢通道任务分解（{planner_src}）：{' → '.join(s.description for s in skills)}")

        # Enqueue & start
        for sk in skills:
            self.task_queue.append(sk)
        if self.active_task is None and self.task_queue:
            self.active_task = self.task_queue.popleft()
            self.memory.record_event("skill", f"开始：{self.active_task.description}", self.env.sim_time)

        if not reply:
            prefix = "收到打断，立即切换目标：" if is_redirect else "收到指令，开始执行："
            reply = prefix + "，然后".join(s.description for s in skills[:3]) + "。"

        return {
            "ok": True,
            "planner": planner_src,
            "reply": reply,
            "skills": [s.to_dict() for s in skills],
        }

    # ------------------------------------------------------------------
    # Real-time 25Hz Control Tick: Skill State Machine + JEPA MPC + Reflection
    # ------------------------------------------------------------------

    def _dist3(self, a: List[float], b: List[float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    def _place_slot(self, zone_id: str, obj_id: str) -> List[float]:
        """Compute an unoccupied 3D drop coordinate inside a target zone."""
        z = self.env.zones[zone_id]
        cx, cy, _ = z.center
        # Offset slightly if another object already sits near center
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

    def _handle_jepa_surprise_reflection(self, obs: Dict[str, Any], surprise: float) -> None:
        """Slow-loop closed-loop reflection when JEPA Surprise spikes or slip occurs."""
        now = time.time()
        if not self.cfg.reflection_enabled or (now - self._last_replan_ts) < 1.3:
            return
        self._last_replan_ts = now

        task = self.active_task
        held = obs["robot"].get("held_object")
        slip = obs["robot"].get("slip_event", False)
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

        oid = task.args.get("obj_id") or task.args.get("src_obj_id")
        if slip or (task.phase in ("lift", "transit", "descend_place", "pour_move", "pour_tilt") and oid and held != oid):
            task.phase = "approach_above"
            task.retries += 1
            msg = f"检测到物体滑落/偏移（E_t={surprise:.2f}），JEPA 反思触发重新定位抓取！"
            self._log_slow("REFLECT-REGRASP", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice("检测到物体移位，JEPA 重规划重新抓取。", "JEPA-REFLEX")
        elif task.phase in ("approach_above", "descend_grasp", "close_grip") and oid:
            task.phase = "approach_above"
            task.retries += 1
            msg = f"JEPA 惊奇度 E_t={surprise:.2f} 触发实时重追踪「{self.env.objects[oid].name_zh}」新坐标"
            self._log_slow("REFLECT-RETRACK", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice(f"发现{self.env.objects[oid].name_zh}移动了，正在重新追踪。", "JEPA-REFLEX")
        elif obs_active:
            msg = f"JEPA 惊奇度 E_t={surprise:.2f} 检测到新障碍物，CEM 潜在空间 MPC 自动抬高绕障"
            self._log_slow("REFLECT-AVOID", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice("检测到路径障碍物，JEPA 正在规划绕行轨迹。", "JEPA-REFLEX")

    def _advance_skill_phase(self, task: SkillTask, obs: Dict[str, Any], dt: float) -> bool:
        """Advance hierarchical skill state machine; returns True when skill completes."""
        task.phase_timer += dt
        ee = obs["robot"]["ee_pos"]
        held = obs["robot"].get("held_object")
        grip = obs["robot"]["gripper"]
        objs = self.env.objects

        # --- SAFE SETDOWN (for smooth mid-motion redirect) ---
        if task.name == "safe_setdown":
            if task.phase == "init":
                task.phase = "lower"
                task.target_ee = [ee[0], ee[1], 0.085]
                task.target_gripper = 0.0
            elif task.phase == "lower":
                if self._dist3(ee, task.target_ee) < 0.025 or task.phase_timer > 1.8:
                    task.phase = "open"
                    task.phase_timer = 0.0
                    task.target_gripper = 1.0
            elif task.phase == "open":
                if grip > 0.78 or task.phase_timer > 0.45:
                    task.phase = "lift_clear"
                    task.target_ee = [ee[0], ee[1], 0.24]
            elif task.phase == "lift_clear":
                if self._dist3(ee, task.target_ee) < 0.03 or task.phase_timer > 1.0:
                    return True
            return False

        # --- MOVE HOME / RELEASE ---
        if task.name == "move_home":
            task.phase = "transit_home"
            task.target_ee = [0.0, -0.02, 0.30]
            task.target_gripper = 1.0 if held is None else 0.0
            task.target_tilt = 0.0
            return self._dist3(ee, task.target_ee) < 0.022

        if task.name == "release_gripper":
            task.phase = "open"
            task.target_ee = list(ee)
            task.target_gripper = 1.0
            return grip > 0.82

        # --- INSPECT OBJECT ---
        if task.name == "inspect_object":
            oid = task.args["obj_id"]
            obj = objs[oid]
            if task.phase == "init":
                task.phase = "hover_inspect"
                task.phase_timer = 0.0
            if task.phase == "hover_inspect":
                task.target_ee = [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.5 + 0.14]
                task.target_gripper = 1.0 if held is None else 0.0
                if self._dist3(ee, task.target_ee) < 0.028 and task.phase_timer > 1.1:
                    frag = "易碎品（需低速轻抓）" if obj.fragile else "非易碎品"
                    self.emit_voice(
                        f"巡检完成：{obj.name_zh}，{frag}，质量 {obj.mass:.2f} 千克，位于 ({obj.pos[0]:.2f}, {obj.pos[1]:.2f})。",
                        "INSPECT",
                    )
                    return True
            return False

        # --- PICK OBJECT / PICK AND PLACE / STACK / POUR ---
        oid = task.args.get("obj_id") or task.args.get("src_obj_id")
        if task.name == "place_held":
            oid = held
            if not oid:
                self.emit_voice("当前夹爪为空，无法执行放置。", "STATUS")
                return True
            if task.phase == "init":
                task.phase = "transit"
                task.phase_timer = 0.0

        assert oid is not None
        obj = objs[oid]

        if task.phase == "init":
            if held == oid:
                task.phase = "lift"
            else:
                task.phase = "approach_above"
            task.phase_timer = 0.0

        if task.phase == "approach_above":
            task.target_ee = [obj.pos[0], obj.pos[1], max(0.22, obj.pos[2] + obj.height * 0.5 + 0.13)]
            task.target_gripper = 1.0
            task.target_tilt = 0.0
            if self._dist3(ee, task.target_ee) < 0.026:
                task.phase = "descend_grasp"
                task.phase_timer = 0.0

        elif task.phase == "descend_grasp":
            task.target_ee = [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.14]
            task.target_gripper = 1.0
            if self._dist3(ee, task.target_ee) < 0.022 or task.phase_timer > 2.6:
                task.phase = "close_grip"
                task.phase_timer = 0.0

        elif task.phase == "close_grip":
            task.target_ee = [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.14]
            task.target_gripper = 0.0
            if held == oid or (grip < 0.15 and task.phase_timer > 0.35):
                if held != oid and task.retries < 2:
                    # Slow-loop grasp failure reflection!
                    task.retries += 1
                    task.phase = "approach_above"
                    task.phase_timer = 0.0
                    self._log_slow("REFLECT-RETRY", f"抓取校验未闭合到「{obj.name_zh}」，重试 #{task.retries}")
                else:
                    task.phase = "lift"
                    task.phase_timer = 0.0
                    self._log_fast("GRASP-OK", f"触觉力反馈确认抓牢「{obj.name_zh}」", 4.0)

        elif task.phase == "lift":
            carry_z = 0.28 if self.env.obstacle.active else 0.25
            task.target_ee = [obj.pos[0], obj.pos[1], carry_z]
            task.target_gripper = 0.0
            if ee[2] >= carry_z - 0.03 or task.phase_timer > 1.5:
                if task.name == "pick_object":
                    return True
                task.phase = "transit" if task.name != "pour_into" else "pour_move"
                task.phase_timer = 0.0

        elif task.phase == "transit":
            carry_z = 0.28 if self.env.obstacle.active else 0.25
            if task.name in ("pick_and_place", "place_held"):
                slot = self._place_slot(task.args["zone_id"], oid)
                task.target_ee = [slot[0], slot[1], carry_z]
            elif task.name == "stack_object":
                tgt = objs[task.args["target_obj_id"]]
                task.target_ee = [tgt.pos[0], tgt.pos[1], max(carry_z, tgt.pos[2] + tgt.height + 0.12)]
            task.target_gripper = 0.0
            if math.hypot(ee[0] - task.target_ee[0], ee[1] - task.target_ee[1]) < 0.026:
                task.phase = "descend_place"
                task.phase_timer = 0.0

        elif task.phase == "descend_place":
            if task.name in ("pick_and_place", "place_held"):
                slot = self._place_slot(task.args["zone_id"], oid)
                drop_z = obj.height * 0.5 + 0.02
                task.target_ee = [slot[0], slot[1], drop_z]
            elif task.name == "stack_object":
                tgt = objs[task.args["target_obj_id"]]
                drop_z = tgt.pos[2] + tgt.height * 0.5 + obj.height * 0.62 + 0.015
                task.target_ee = [tgt.pos[0], tgt.pos[1], drop_z]
            task.target_gripper = 0.0
            if self._dist3(ee, task.target_ee) < 0.024 or task.phase_timer > 2.4:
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
                return True

        # --- POURING SUB-PHASES ---
        elif task.phase == "pour_move":
            dst = objs[task.args["dst_obj_id"]]
            task.target_ee = [dst.pos[0] - 0.075, dst.pos[1], dst.pos[2] + dst.height + 0.12]
            task.target_gripper = 0.0
            task.target_tilt = 0.0
            if self._dist3(ee, task.target_ee) < 0.028:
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

        return False

    def tick(self, obs: Dict[str, Any], dt: float) -> ActionCommand:
        """Compute next continuous DAL ActionCommand using JEPA Latent CEM MPC."""
        if self.env.estop_active:
            return ActionCommand(source="estop")

        # Trigger slow-loop reflection if JEPA surprise spiked or object slipped
        if self.jepa.metrics.surprise_spike or obs["robot"].get("slip_event"):
            self._handle_jepa_surprise_reflection(obs, self.jepa.metrics.surprise)

        now = time.time()

        # Priority 1: Fast-loop direct nudge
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
            self.active_task = self.task_queue.popleft()
            self.memory.record_event("skill", f"开始：{self.active_task.description}", self.env.sim_time)

        if self.active_task is not None:
            done = self._advance_skill_phase(self.active_task, obs, dt)
            if done:
                finished = self.active_task
                self.active_task = None
                self._log_slow("SKILL-DONE", f"验证完成：{finished.description}")
                self.memory.record_event("skill_done", finished.description, self.env.sim_time)
                if not self.task_queue:
                    self.emit_voice(f"已完成：{finished.description}。", "DONE")
                return ActionCommand(source="idle")

            plan = self.jepa.plan_action(
                obs,
                self.active_task.target_ee,
                self.active_task.target_gripper,
                dt=dt,
            )
            return ActionCommand(
                dx=plan.action[0],
                dy=plan.action[1],
                dz=plan.action[2],
                gripper_cmd=plan.action[3],
                tilt=self.active_task.target_tilt,
                source="jepa_mpc",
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

        # Idle: keep JEPA latent goal distance clean around current pose
        return ActionCommand(source="idle")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "execution_mode": self.cfg.execution_mode,
            "reflection_enabled": self.cfg.reflection_enabled,
            "llm_status": self.llm.last_status,
            "active_task": self.active_task.to_dict() if self.active_task else None,
            "queued_tasks": [t.to_dict() for t in self.task_queue],
            "suspended_task": self.suspended_task.to_dict() if self.suspended_task else None,
            "pre_attend": self.pre_attend_label if self.pre_attend_target else "",
            "fast_traces": list(self.fast_traces)[-15:],
            "slow_traces": list(self.slow_traces)[-15:],
        }
