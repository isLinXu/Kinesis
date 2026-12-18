"""Embodied Episodic & Spatial Memory for Kinesis.

Tracks 3D object spatial trajectories, workspace zone transitions, spoken utterances,
barge-in interrupts, JEPA surprise spikes, and skill reflections over a queryable
temporal sliding window.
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
    kind: str  # "speech" | "barge_in" | "qa" | "skill" | "jepa_surprise" | "reflection" | "disturbance" | "estop"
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
    """Cross-zone temporal spatial memory supporting natural-language time-range recall."""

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

    def reset(self) -> None:
        self.keyframes.clear()
        self.events.clear()
        self._event_seq = 0
        self._last_kf_time = 0.0
        self.object_ledger.clear()
        self.completed_skills.clear()
        self.peak_surprise = 0.0
        self.peak_surprise_sim_time = 0.0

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
    ) -> str:
        """Answer mid-task or historical Read-Only Q&A using Embodied Memory + live sensors."""
        low = query.lower()
        objects = obs["objects"]
        zones = obs["zones"]
        robot = obs["robot"]
        held = robot.get("held_object")

        # 1. Asking what robot is currently holding / doing
        if any(k in low for k in ["抓的是什么", "拿着什么", "拿的是", "在做什么", "当前任务", "holding", "doing", "status"]):
            held_str = f"正抓着「{objects[held]['name_zh']}」（握力 {robot['grip_force']:.2f}）" if held else "当前空手未抓取物体"
            task_str = f"正在执行：{active_task_desc}" if active_task_desc else "目前处于待命状态"
            return f"机械臂{held_str}，{task_str}；JEPA 轨迹安全评分 {jepa_metrics.get('trajectory_score', 100):.0f}/100。"

        # 2. Asking about JEPA surprise / world model / collision risk
        if any(k in low for k in ["jepa", "惊奇", "碰撞", "预测", "世界模型", "surprise", "collision", "score", "评分"]):
            return (
                f"JEPA 实时状态：潜在空间惊奇度 E_t={jepa_metrics.get('surprise', 0):.3f} "
                f"（历史峰值 {self.peak_surprise:.3f} @ t={self.peak_surprise_sim_time:.1f}s），"
                f"CEM 轨迹安全分 {jepa_metrics.get('trajectory_score', 100):.1f}/100，"
                f"碰撞风险 {jepa_metrics.get('collision_risk', 0) * 100:.0f}%，"
                f"在线自监督更新 {jepa_metrics.get('update_steps', 0)} 步。"
            )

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

        # 3. Asking about completed tasks / history / interrupts
        if any(k in low for k in ["完成", "做过", "历史", "刚才", "记录", "记忆", "打断", "history", "memory", "done", "之前", "秒前"]):
            # Check if asking specifically where an object was earlier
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
            done_part = f"已完成 {len(self.completed_skills)} 项技能" if self.completed_skills else "暂无已完成技能"
            summary_items = "；".join(f"[{e.kind}] {e.summary}" for e in recent[-3:])
            return f"具身记忆回溯（{done_part}，共 {len(self.keyframes)} 个时空关键帧）：最近事件包括：{summary_items}。"

        # 4. Asking where a specific object is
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

        # 5. General workspace overview
        desc_list = []
        for odata in objects.values():
            z_id = odata.get("zone")
            loc = zones[z_id]["name_zh"] if (z_id and z_id in zones) else ("夹爪中" if odata.get("grasped") else "工作台")
            desc_list.append(f"{odata['name_zh']}({loc})")
        obs_str = "存在动态障碍物" if obs.get("obstacle", {}).get("active") else "无障碍物"
        return f"当前场景包含 5 个物体：{'、'.join(desc_list)}；{obs_str}。你可以随时询问任意物体坐标或历史记忆。"

    def snapshot(self) -> Dict[str, Any]:
        return {
            "keyframe_count": len(self.keyframes),
            "event_count": len(self.events),
            "completed_skills": list(self.completed_skills[-10:]),
            "peak_surprise": round(self.peak_surprise, 4),
            "events": [e.to_dict() for e in list(self.events)[-24:]],
            "object_ledger": list(self.object_ledger.values()),
        }
