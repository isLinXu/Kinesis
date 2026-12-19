"""Embodied Episodic, Spatial & Active Operational Memory for Kinesis RUA.

Tracks:
  1. 3D object spatial trajectories & workspace zone transitions (temporal sliding window)
  2. Discourse & coreference state (last mentioned object/zone, last disturbed object)
  3. Active Operational Lessons learned from slips, obstacles, and recovery failures —
     automatically fed back into DualSpeedAgent planning & JEPA risk thresholds!
  4. Multi-embodiment Read-Only Q&A without halting active motor control.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional


@dataclass
class MemoryEvent:
    event_id: int
    ts: float
    sim_time: float
    kind: str  # "speech" | "barge_in" | "qa" | "skill" | "jepa_surprise" | "reflection" | "disturbance" | "estop" | "lesson"
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.event_id,
            "ts": round(self.ts, 2),
            "sim_time": round(self.sim_time, 2),
            "kind": self.kind,
            "summary": self.summary,
            "details": self.details,
        }


@dataclass
class OperationalLesson:
    """Actionable control/planning prior distilled from runtime failures or disturbances."""

    lesson_id: str
    scope: str  # "obj:<obj_id>" | "zone:<zone_id>" | "global"
    rule: str  # "gentle_grasp" | "high_vigilance" | "high_arc_transit" | "verify_strict"
    reason: str
    speed_scale: float = 1.0
    force_limit: Optional[float] = None
    carry_z_bonus: float = 0.0
    count: int = 1
    updated_sim_time: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.lesson_id,
            "scope": self.scope,
            "rule": self.rule,
            "reason": self.reason,
            "speed_scale": round(self.speed_scale, 2),
            "force_limit": round(self.force_limit, 2) if self.force_limit is not None else None,
            "carry_z_bonus": round(self.carry_z_bonus, 3),
            "count": self.count,
            "sim_time": round(self.updated_sim_time, 2),
        }


@dataclass
class SpatialKeyframe:
    ts: float
    sim_time: float
    ee_pos: List[float]
    held_object: Optional[str]
    object_positions: Dict[str, List[float]]
    object_zones: Dict[str, Optional[str]]
    surprise: float
    trajectory_score: float
    active_task: str


class EmbodiedMemory:
    """Cross-zone temporal spatial memory with active constraint learning & discourse tracking."""

    def __init__(self, max_keyframes: int = 400, max_events: int = 200) -> None:
        self.max_keyframes = max_keyframes
        self.keyframes: Deque[SpatialKeyframe] = deque(maxlen=max_keyframes)
        self.events: Deque[MemoryEvent] = deque(maxlen=max_events)
        self._event_seq: int = 0
        self._last_kf_time: float = 0.0
        self.object_ledger: Dict[str, Dict[str, Any]] = {}
        self.completed_skills: List[str] = []
        self.peak_surprise: float = 0.0
        self.peak_surprise_sim_time: float = 0.0

        # Active Discourse & Coreference State
        self.last_mentioned_obj_id: Optional[str] = None
        self.last_mentioned_zone_id: Optional[str] = None
        self.last_disturbed_obj_id: Optional[str] = None
        self.last_task_summary: str = ""

        # Active Operational Lessons (closed-loop memory -> planner priors!)
        self.lessons: Dict[str, OperationalLesson] = {}

    def reset(self) -> None:
        self.keyframes.clear()
        self.events.clear()
        self._event_seq = 0
        self._last_kf_time = 0.0
        self.object_ledger.clear()
        self.completed_skills.clear()
        self.peak_surprise = 0.0
        self.peak_surprise_sim_time = 0.0
        self.last_mentioned_obj_id = None
        self.last_mentioned_zone_id = None
        self.last_disturbed_obj_id = None
        self.last_task_summary = ""
        self.lessons.clear()

    def note_reference(
        self,
        obj_id: Optional[str] = None,
        zone_id: Optional[str] = None,
        disturbed_obj_id: Optional[str] = None,
        task_summary: Optional[str] = None,
    ) -> None:
        """Update discourse focus so follow-up anaphora ('把它', '刚才那个') resolves cleanly."""
        if obj_id:
            self.last_mentioned_obj_id = obj_id
        if zone_id:
            self.last_mentioned_zone_id = zone_id
        if disturbed_obj_id:
            self.last_disturbed_obj_id = disturbed_obj_id
            self.last_mentioned_obj_id = disturbed_obj_id
        if task_summary:
            self.last_task_summary = task_summary

    def learn_lesson(
        self,
        scope: str,
        rule: str,
        reason: str,
        sim_time: float,
        speed_scale: float = 1.0,
        force_limit: Optional[float] = None,
        carry_z_bonus: float = 0.0,
    ) -> OperationalLesson:
        """Distill or reinforce an operational lesson that actively guides future planning."""
        key = f"{scope}:{rule}"
        if key in self.lessons:
            les = self.lessons[key]
            les.count += 1
            les.speed_scale = min(les.speed_scale, speed_scale)
            if force_limit is not None:
                les.force_limit = min(les.force_limit, force_limit) if les.force_limit is not None else force_limit
            les.carry_z_bonus = max(les.carry_z_bonus, carry_z_bonus)
            les.reason = reason
            les.updated_sim_time = sim_time
            return les

        les = OperationalLesson(
            lesson_id=key,
            scope=scope,
            rule=rule,
            reason=reason,
            speed_scale=speed_scale,
            force_limit=force_limit,
            carry_z_bonus=carry_z_bonus,
            count=1,
            updated_sim_time=sim_time,
        )
        self.lessons[key] = les
        self.record_event("lesson", f"记忆固化策略 [{scope}]：{reason}", sim_time, les.to_dict())
        return les

    def get_planning_priors(
        self,
        obj_id: Optional[str] = None,
        zone_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Query learned constraints relevant to a candidate (obj_id, zone_id) skill."""
        gentle_mode = False
        speed_scale = 1.0
        force_limit: Optional[float] = None
        carry_z_bonus = 0.0
        high_vigilance = False
        applied: List[Dict[str, Any]] = []

        scopes = {"global"}
        if obj_id:
            scopes.add(f"obj:{obj_id}")
        if zone_id:
            scopes.add(f"zone:{zone_id}")

        for les in self.lessons.values():
            if les.scope not in scopes:
                continue
            applied.append(les.to_dict())
            if les.rule in ("gentle_grasp", "verify_strict"):
                gentle_mode = True
            if les.rule == "high_vigilance":
                high_vigilance = True
            speed_scale = min(speed_scale, les.speed_scale)
            if les.force_limit is not None:
                force_limit = min(force_limit, les.force_limit) if force_limit is not None else les.force_limit
            carry_z_bonus = max(carry_z_bonus, les.carry_z_bonus)

        return {
            "gentle_mode": gentle_mode,
            "speed_scale": round(speed_scale, 2),
            "force_limit": round(force_limit, 2) if force_limit is not None else None,
            "carry_z_bonus": round(carry_z_bonus, 3),
            "high_vigilance": high_vigilance,
            "applied_lessons": applied,
        }

    def record_event(
        self,
        kind: str,
        summary: str,
        sim_time: float,
        details: Optional[Dict[str, Any]] = None,
    ) -> MemoryEvent:
        self._event_seq += 1
        evt = MemoryEvent(
            event_id=self._event_seq,
            ts=time.time(),
            sim_time=sim_time,
            kind=kind,
            summary=summary,
            details=details or {},
        )
        self.events.append(evt)
        if kind == "skill_done":
            self.completed_skills.append(summary)
        return evt

    def record_observation(
        self,
        obs: Dict[str, Any],
        jepa_metrics: Dict[str, Any],
        active_task: str,
        force: bool = False,
    ) -> None:
        now = time.time()
        surprise = float(jepa_metrics.get("surprise", 0.0))
        sim_time = float(obs.get("sim_time", 0.0))

        if surprise > self.peak_surprise:
            self.peak_surprise = surprise
            self.peak_surprise_sim_time = sim_time

        # Update per-object spatial ledger
        for oid, odata in obs["objects"].items():
            pos = odata["pos"]
            zone = odata.get("zone")
            if oid not in self.object_ledger:
                self.object_ledger[oid] = {
                    "id": oid,
                    "name_zh": odata["name_zh"],
                    "initial_pos": list(pos),
                    "current_pos": list(pos),
                    "current_zone": zone,
                    "zone_history": [zone] if zone else [],
                    "move_count": 0,
                    "last_moved_sim_time": sim_time,
                }
            else:
                entry = self.object_ledger[oid]
                prev = entry["current_pos"]
                moved = ((pos[0] - prev[0]) ** 2 + (pos[1] - prev[1]) ** 2 + (pos[2] - prev[2]) ** 2) ** 0.5
                if moved > 0.035:
                    entry["move_count"] += 1
                    entry["last_moved_sim_time"] = sim_time
                entry["current_pos"] = list(pos)
                if zone != entry["current_zone"]:
                    entry["current_zone"] = zone
                    if zone:
                        entry["zone_history"].append(zone)

        if not force and (now - self._last_kf_time) < 0.45:
            return
        self._last_kf_time = now

        kf = SpatialKeyframe(
            ts=now,
            sim_time=sim_time,
            ee_pos=list(obs["robot"]["ee_pos"]),
            held_object=obs["robot"].get("held_object"),
            object_positions={oid: list(o["pos"]) for oid, o in obs["objects"].items()},
            object_zones={oid: o.get("zone") for oid, o in obs["objects"].items()},
            surprise=surprise,
            trajectory_score=float(jepa_metrics.get("trajectory_score", 100.0)),
            active_task=active_task,
        )
        self.keyframes.append(kf)

    def recall_position_seconds_ago(self, obj_id: str, seconds_ago: float) -> Optional[Dict[str, Any]]:
        if not self.keyframes:
            return None
        target_ts = time.time() - seconds_ago
        best_kf = min(self.keyframes, key=lambda k: abs(k.ts - target_ts))
        if obj_id in best_kf.object_positions:
            return {
                "sim_time": round(best_kf.sim_time, 1),
                "pos": best_kf.object_positions[obj_id],
                "zone": best_kf.object_zones.get(obj_id),
            }
        return None

    def answer_query(
        self,
        query: str,
        obs: Dict[str, Any],
        jepa_metrics: Dict[str, Any],
        active_task_desc: str,
        extra_ctx: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Answer mid-task or historical Read-Only Q&A using Embodied Memory + live multi-embodiment state."""
        low = query.lower()
        objects = obs["objects"]
        zones = obs["zones"]
        robot = obs["robot"]
        held = robot.get("held_object")
        ctx = extra_ctx or {}

        parts: List[str] = []

        # 0. Terrain / simulation environment query (composable with other questions!)
        if any(k in low for k in ["地形", "环境", "场景", "terrain", "environment", "world"]):
            env_info = ctx.get("environment") or {}
            if env_info:
                parts.append(
                    f"当前处于「{env_info.get('name_zh', env_info.get('env_id', 'unknown'))}」"
                    f"（摩擦系数 μ={env_info.get('friction', 0.8)}）"
                )

        # 1. Active learned lessons / operational constraints query
        if any(k in low for k in ["经验", "教训", "约束", "策略", "学到", "lesson", "learned", "prior"]):
            if self.lessons:
                l_str = "；".join(f"{l.scope}:{l.reason}" for l in list(self.lessons.values())[-3:])
                parts.append(f"已固化 {len(self.lessons)} 条具身控制经验：{l_str}")
            else:
                parts.append("当前尚未触发异常滑脱/障碍，暂未固化额外限制经验")

        # 2. Asking what robot is currently holding / doing
        if any(k in low for k in ["抓的是什么", "在抓什么", "拿着什么", "拿的是", "在做什么", "当前任务", "holding", "doing", "status"]):
            held_str = f"正抓着「{objects[held]['name_zh']}」（握力 {robot['grip_force']:.2f}）" if held else "当前空手未抓取物体"
            task_str = f"正在执行：{active_task_desc}" if active_task_desc else "目前处于待命状态"
            parts.append(f"机械臂{held_str}，{task_str}；JEPA 轨迹安全评分 {jepa_metrics.get('trajectory_score', 100):.0f}/100")

        # 3. Asking about JEPA surprise / world model / collision risk / safety gate
        if any(k in low for k in ["jepa", "惊奇", "碰撞", "预测", "世界模型", "安全门", "surprise", "collision", "score", "评分"]):
            sg = ctx.get("safety_gate") or {}
            sg_note = f"，安全门控拦截 {sg.get('interventions', 0)} 次" if sg else ""
            parts.append(
                f"JEPA 实时状态：潜空间惊奇度 E_t={jepa_metrics.get('surprise', 0):.3f} "
                f"（峰值 {self.peak_surprise:.3f} @ t={self.peak_surprise_sim_time:.1f}s），"
                f"CEM 评分 {jepa_metrics.get('trajectory_score', 100):.1f}/100，"
                f"碰撞风险 {jepa_metrics.get('collision_risk', 0) * 100:.0f}%{sg_note}"
            )

        if parts:
            return "；".join(parts) + "。"

        # Helper to match object aliases cleanly in Chinese & English
        short_map = {
            "red_mug": ["红杯", "红色杯", "马克杯", "mug"],
            "blue_cube": ["蓝块", "蓝色块", "方块", "积木", "cube", "block"],
            "green_bottle": ["绿瓶", "绿色瓶", "饮料瓶", "瓶子", "bottle"],
            "yellow_glass": ["黄杯", "黄色杯", "玻璃杯", "glass"],
            "orange_apple": ["苹果", "橙子", "水果", "apple", "fruit"],
        }

        def match_obj(oid: str, odata: Dict[str, Any]) -> bool:
            tokens = [oid, odata["name_zh"], odata["name_en"].lower(), odata["color_name"]] + short_map.get(oid, [])
            return any(tok in low for tok in tokens)

        # 4. Asking about completed tasks / history / interrupts
        if any(k in low for k in ["完成", "做过", "历史", "刚才", "记录", "记忆", "打断", "history", "memory", "done", "之前", "秒前"]):
            for oid, odata in objects.items():
                if match_obj(oid, odata):
                    if any(w in low for w in ["刚才", "之前", "秒前", "在哪", "哪里", "ago", "earlier", "where"]):
                        past = self.recall_position_seconds_ago(oid, 12.0)
                        if past:
                            p = past["pos"]
                            return f"记忆回溯（t={past['sim_time']}s）：{odata['name_zh']} 位于坐标 ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})。"

            recent = list(self.events)[-5:]
            if not recent:
                return "具身记忆时间线刚初始化，尚未记录操作事件。"
            done_part = f"已完成 {len(self.completed_skills)} 项验证技能" if self.completed_skills else "暂无已完成技能"
            lesson_part = f"，沉淀 {len(self.lessons)} 条控制经验" if self.lessons else ""
            summary_items = "；".join(f"[{e.kind}] {e.summary}" for e in recent[-3:])
            return f"具身记忆回溯（{done_part}{lesson_part}，共 {len(self.keyframes)} 个时空关键帧）：最近事件：{summary_items}。"

        # 5. Asking where a specific object is
        for oid, odata in objects.items():
            if match_obj(oid, odata):
                p = odata["pos"]
                z_id = odata.get("zone")
                z_str = f"位于 {zones[z_id]['name_zh']}" if (z_id and z_id in zones) else "位于桌面自由区"
                if odata.get("grasped"):
                    z_str = "正被机械臂夹爪抓持在空中"
                ledger = self.object_ledger.get(oid, {})
                moves = ledger.get("move_count", 0)
                return f"{odata['name_zh']} 当前{z_str}，3D 坐标 ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})，累计移动 {moves} 次。"

        # 6. General workspace overview
        desc_list = []
        for odata in objects.values():
            z_id = odata.get("zone")
            loc = zones[z_id]["name_zh"] if (z_id and z_id in zones) else ("夹爪中" if odata.get("grasped") else "工作台")
            desc_list.append(f"{odata['name_zh']}({loc})")
        obs_str = "存在动态障碍物" if obs.get("obstacle", {}).get("active") else "无障碍物"
        return f"当前场景包含 5 个物体：{'、'.join(desc_list)}；{obs_str}。你可以随时询问任意物体坐标、地形状态或学习到的控制经验。"

    def snapshot(self) -> Dict[str, Any]:
        return {
            "keyframe_count": len(self.keyframes),
            "event_count": len(self.events),
            "completed_skills": list(self.completed_skills[-10:]),
            "peak_surprise": round(self.peak_surprise, 4),
            "events": [e.to_dict() for e in list(self.events)[-24:]],
            "object_ledger": list(self.object_ledger.values()),
            "lessons": [l.to_dict() for l in self.lessons.values()],
            "discourse": {
                "last_mentioned_obj": self.last_mentioned_obj_id,
                "last_mentioned_zone": self.last_mentioned_zone_id,
                "last_disturbed_obj": self.last_disturbed_obj_id,
                "last_task": self.last_task_summary,
            },
        }
