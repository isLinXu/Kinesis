"""Open-Ended Motion Synthesis, Parametric Trajectory Compiler & Custom Skill Store.

Breaks Kinesis out of fixed discrete action presets by providing:
  1. Parametric 3D Cartesian trajectory generators (arbitrary geometric shapes,
     expressive arm gestures, tabletop scans, object orbits, tapping, shaking).
  2. Arbitrary 2D path generators for Unitree Go2 & NVIDIA Microduck.
  3. Safety-clamped waypoint sanitization so even novel LLM-invented motions
     stay inside physical workspace bounds and pass through JEPA MPC + CBF.
  4. Zero-key bilingual (ZH/EN) natural-language compiler for open-ended motions
     (arbitrary coordinates, cm/m relative offsets, spatial-relation placements,
     pushing/sliding, drawing, swapping, lining up, custom finger counts/poses).
  5. Persistent `CustomSkillStore` allowing users to save any composed or
     just-executed action sequence under a custom name and invoke it by voice/text.
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


TABLE_X_SAFE = (-0.46, 0.46)
TABLE_Y_SAFE = (-0.26, 0.26)
EE_Z_SAFE = (0.055, 0.48)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def sanitize_waypoints(
    raw_waypoints: Any,
    cur_ee: Optional[List[float]] = None,
    relative: bool = False,
    max_points: int = 64,
) -> List[Dict[str, Any]]:
    """Validate and safety-clamp arbitrary 3D Cartesian keyframes into physical workspace bounds."""
    if not isinstance(raw_waypoints, list):
        return []
    base = list(cur_ee) if (cur_ee and len(cur_ee) >= 3) else [0.0, -0.02, 0.28]
    clean: List[Dict[str, Any]] = []
    for item in raw_waypoints[:max_points]:
        pos: Optional[List[float]] = None
        gripper: Optional[float] = None
        tilt: float = 0.0
        hold_s: float = 0.08
        speed: float = 0.90
        push_contact: bool = False
        label: str = ""

        if isinstance(item, (list, tuple)) and len(item) >= 3:
            pos = [float(item[0]), float(item[1]), float(item[2])]
        elif isinstance(item, dict):
            raw_pos = item.get("pos") or item.get("xyz") or item.get("target")
            if isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 3:
                pos = [float(raw_pos[0]), float(raw_pos[1]), float(raw_pos[2])]
            elif all(k in item for k in ("x", "y", "z")):
                pos = [float(item["x"]), float(item["y"]), float(item["z"])]
            elif any(k in item for k in ("dx", "dy", "dz")):
                pos = [
                    base[0] + float(item.get("dx", 0.0)),
                    base[1] + float(item.get("dy", 0.0)),
                    base[2] + float(item.get("dz", 0.0)),
                ]
            if item.get("gripper") is not None:
                gripper = _clamp(float(item["gripper"]), 0.0, 1.0)
            if item.get("tilt") is not None:
                tilt = _clamp(float(item["tilt"]), -1.15, 1.15)
            if item.get("hold_s") is not None:
                hold_s = _clamp(float(item["hold_s"]), 0.0, 3.0)
            elif item.get("hold") is not None:
                hold_s = _clamp(float(item["hold"]), 0.0, 3.0)
            if item.get("speed") is not None:
                speed = _clamp(float(item["speed"]), 0.25, 1.25)
            push_contact = bool(item.get("push_contact", False))
            label = str(item.get("label", ""))

        if pos is None or any(not math.isfinite(v) for v in pos):
            continue
        if relative and not (isinstance(item, dict) and any(k in item for k in ("dx", "dy", "dz"))):
            pos = [base[0] + pos[0], base[1] + pos[1], base[2] + pos[2]]

        clamped = [
            round(_clamp(pos[0], TABLE_X_SAFE[0], TABLE_X_SAFE[1]), 4),
            round(_clamp(pos[1], TABLE_Y_SAFE[0], TABLE_Y_SAFE[1]), 4),
            round(_clamp(pos[2], EE_Z_SAFE[0], EE_Z_SAFE[1]), 4),
        ]
        wp: Dict[str, Any] = {
            "pos": clamped,
            "tilt": round(tilt, 3),
            "hold_s": round(hold_s, 3),
            "speed": round(speed, 2),
            "push_contact": push_contact,
        }
        if gripper is not None:
            wp["gripper"] = round(gripper, 3)
        if label:
            wp["label"] = label
        clean.append(wp)
        if relative:
            base = clamped
    return clean


def generate_shape_waypoints(
    shape: str,
    center: Optional[List[float]] = None,
    radius: float = 0.095,
    plane: str = "xy",
    repeat: int = 1,
    gripper: Optional[float] = None,
    speed: float = 0.92,
) -> List[Dict[str, Any]]:
    """Synthesize smooth 3D Cartesian waypoints for geometric shapes & expressive arm motions."""
    s = str(shape or "circle").strip().lower()
    cx, cy, cz = (
        float(center[0]) if center and len(center) >= 1 else 0.0,
        float(center[1]) if center and len(center) >= 2 else 0.02,
        float(center[2]) if center and len(center) >= 3 else 0.27,
    )
    r = _clamp(radius, 0.035, 0.18)
    reps = max(1, min(4, int(repeat)))
    pl = str(plane or "xy").strip().lower()

    def _map_2d(u: float, v: float, w: float = 0.0) -> List[float]:
        if pl == "xz":
            return [cx + u, cy + w, cz + v]
        if pl == "yz":
            return [cx + w, cy + u, cz + v]
        return [cx + u, cy + v, cz + w]

    pts_3d: List[Dict[str, Any]] = []

    if s in ("circle", "orbit", "loop", "round"):
        n = 16
        for _ in range(reps):
            for i in range(n + 1):
                th = 2.0 * math.pi * i / n
                pts_3d.append({"pos": _map_2d(r * math.cos(th), r * math.sin(th)), "hold_s": 0.04, "speed": speed})
    elif s in ("square", "rect", "box"):
        corners = [(-r, -r), (r, -r), (r, r), (-r, r), (-r, -r)]
        for _ in range(reps):
            for u, v in corners:
                pts_3d.append({"pos": _map_2d(u, v), "hold_s": 0.12, "speed": speed})
    elif s in ("triangle", "tri"):
        corners = [
            (0.0, r),
            (r * math.sin(2.0 * math.pi / 3.0), r * math.cos(2.0 * math.pi / 3.0)),
            (r * math.sin(4.0 * math.pi / 3.0), r * math.cos(4.0 * math.pi / 3.0)),
            (0.0, r),
        ]
        for _ in range(reps):
            for u, v in corners:
                pts_3d.append({"pos": _map_2d(u, v), "hold_s": 0.12, "speed": speed})
    elif s in ("figure8", "eight", "infinity", "8"):
        n = 20
        for _ in range(reps):
            for i in range(n + 1):
                t = 2.0 * math.pi * i / n
                u = r * 1.25 * math.sin(t)
                v = r * 0.72 * math.sin(2.0 * t)
                pts_3d.append({"pos": _map_2d(u, v), "hold_s": 0.03, "speed": speed})
    elif s in ("heart", "love"):
        # Parametric heart curve scaled cleanly into radius r
        pl = "xz" if plane == "auto" else pl
        n = 20
        for _ in range(reps):
            for i in range(n + 1):
                t = 2.0 * math.pi * i / n
                hx = 16.0 * (math.sin(t) ** 3)
                hy = 13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t)
                u = (hx / 17.0) * r * 1.15
                v = (hy / 17.0) * r * 1.15
                pts_3d.append({"pos": _map_2d(u, v), "hold_s": 0.04, "speed": speed * 0.92})
    elif s in ("star", "pentagram"):
        pts_uv = []
        for k in range(11):
            ang = math.pi / 2.0 + k * math.pi / 5.0
            rad = r * 1.15 if (k % 2 == 0) else r * 0.48
            pts_uv.append((rad * math.cos(ang), rad * math.sin(ang)))
        for _ in range(reps):
            for u, v in pts_uv:
                pts_3d.append({"pos": _map_2d(u, v), "hold_s": 0.08, "speed": speed})
    elif s in ("spiral", "helix"):
        n = 20
        z0 = max(0.14, cz - 0.06)
        z1 = min(0.42, cz + 0.12)
        for i in range(n + 1):
            frac = i / float(n)
            th = 4.0 * math.pi * frac
            ri = r * (0.35 + 0.75 * frac)
            pts_3d.append({
                "pos": [cx + ri * math.cos(th), cy + ri * math.sin(th), z0 + (z1 - z0) * frac],
                "hold_s": 0.03,
                "speed": speed,
            })
    elif s in ("zigzag", "z"):
        pts_uv = [(-r * 1.2, r * 0.8), (r * 1.2, r * 0.8), (-r * 1.2, -r * 0.8), (r * 1.2, -r * 0.8)]
        for _ in range(reps):
            for u, v in pts_uv:
                pts_3d.append({"pos": _map_2d(u, v), "hold_s": 0.10, "speed": speed})
    elif s in ("arc", "rainbow", "bridge"):
        n = 10
        for _ in range(reps):
            for i in range(n + 1):
                th = math.pi * (1.0 - i / float(n))
                pts_3d.append({
                    "pos": [cx + r * 1.4 * math.cos(th), cy, cz + r * 0.9 * math.sin(th)],
                    "hold_s": 0.04,
                    "speed": speed,
                })
    elif s in ("wave", "greet", "hello", "salute"):
        z_hi = max(0.34, min(0.44, cz + 0.08))
        pts_3d.append({"pos": [cx, cy, z_hi], "tilt": 0.0, "hold_s": 0.12, "speed": 1.0})
        for _ in range(max(2, reps + 1)):
            pts_3d.append({"pos": [cx - 0.11, cy, z_hi + 0.02], "tilt": -0.55, "hold_s": 0.10, "speed": 1.1})
            pts_3d.append({"pos": [cx + 0.11, cy, z_hi + 0.02], "tilt": 0.55, "hold_s": 0.10, "speed": 1.1})
        pts_3d.append({"pos": [cx, cy, z_hi], "tilt": 0.0, "hold_s": 0.10, "speed": 0.95})
    elif s in ("nod", "bow", "yes"):
        z_hi = max(0.32, min(0.42, cz + 0.04))
        for _ in range(max(2, reps + 1)):
            pts_3d.append({"pos": [cx, cy + 0.02, z_hi - 0.09], "tilt": 0.62, "hold_s": 0.12, "speed": 1.0})
            pts_3d.append({"pos": [cx, cy - 0.01, z_hi], "tilt": -0.15, "hold_s": 0.12, "speed": 1.0})
        pts_3d.append({"pos": [cx, cy, z_hi], "tilt": 0.0, "hold_s": 0.08, "speed": 0.9})
    elif s in ("shake", "wiggle", "mix", "stir"):
        z_sh = max(0.24, min(0.38, cz))
        for _ in range(max(3, reps + 2)):
            pts_3d.append({"pos": [cx - 0.055, cy, z_sh], "tilt": -0.42, "hold_s": 0.05, "speed": 1.15})
            pts_3d.append({"pos": [cx + 0.055, cy, z_sh], "tilt": 0.42, "hold_s": 0.05, "speed": 1.15})
        pts_3d.append({"pos": [cx, cy, z_sh], "tilt": 0.0, "hold_s": 0.10, "speed": 0.9})
    elif s in ("scan_table", "scan", "sweep", "patrol"):
        z_sc = 0.30
        pts_3d = [
            {"pos": [-0.36, 0.18, z_sc], "hold_s": 0.15, "speed": 0.85},
            {"pos": [0.36, 0.18, z_sc], "hold_s": 0.15, "speed": 0.85},
            {"pos": [0.36, 0.0, z_sc], "hold_s": 0.15, "speed": 0.85},
            {"pos": [-0.36, 0.0, z_sc], "hold_s": 0.15, "speed": 0.85},
            {"pos": [-0.36, -0.16, z_sc], "hold_s": 0.15, "speed": 0.85},
            {"pos": [0.36, -0.16, z_sc], "hold_s": 0.15, "speed": 0.85},
            {"pos": [0.0, -0.02, 0.30], "hold_s": 0.10, "speed": 0.90},
        ]
    elif s in ("tap", "poke", "press", "knock"):
        z_top = max(0.20, cz + 0.09)
        z_hit = max(0.068, cz)
        for _ in range(max(1, reps)):
            pts_3d.append({"pos": [cx, cy, z_top], "gripper": 0.0, "hold_s": 0.08, "speed": 0.95})
            pts_3d.append({"pos": [cx, cy, z_hit], "gripper": 0.0, "hold_s": 0.14, "speed": 0.72, "push_contact": True})
            pts_3d.append({"pos": [cx, cy, z_top], "gripper": 0.0, "hold_s": 0.10, "speed": 0.95})
    else:
        # Default fallback: clean circular sweep
        for i in range(13):
            th = 2.0 * math.pi * i / 12.0
            pts_3d.append({"pos": _map_2d(r * math.cos(th), r * math.sin(th)), "hold_s": 0.04, "speed": speed})

    if gripper is not None:
        for wp in pts_3d:
            wp.setdefault("gripper", gripper)
    return sanitize_waypoints(pts_3d, cur_ee=[cx, cy, cz], relative=False)


def generate_mobile_waypoints(
    shape: str,
    center: Tuple[float, float],
    radius: float,
    x_bounds: Tuple[float, float],
    y_bounds: Tuple[float, float],
) -> List[List[float]]:
    """Generate geofenced 2D ground/tabletop path waypoints for Go2 or Microduck."""
    s = str(shape or "square").strip().lower()
    cx, cy = float(center[0]), float(center[1])
    r = max(0.06, float(radius))
    raw: List[Tuple[float, float]] = []

    if s in ("square", "rect", "box"):
        raw = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r), (cx - r, cy - r)]
    elif s in ("triangle", "tri"):
        raw = [
            (cx, cy + r),
            (cx + r * 0.87, cy - r * 0.5),
            (cx - r * 0.87, cy - r * 0.5),
            (cx, cy + r),
        ]
    elif s in ("figure8", "eight", "8", "infinity"):
        for i in range(13):
            t = 2.0 * math.pi * i / 12.0
            raw.append((cx + r * 1.2 * math.sin(t), cy + r * 0.7 * math.sin(2.0 * t)))
    elif s in ("zigzag", "z"):
        raw = [(cx - r, cy + r * 0.7), (cx + r, cy + r * 0.7), (cx - r, cy - r * 0.7), (cx + r, cy - r * 0.7)]
    else:  # circle / orbit / star
        n = 10
        for i in range(n + 1):
            th = 2.0 * math.pi * i / n
            raw.append((cx + r * math.cos(th), cy + r * math.sin(th)))

    return [
        [round(_clamp(x, x_bounds[0], x_bounds[1]), 3), round(_clamp(y, y_bounds[0], y_bounds[1]), 3)]
        for x, y in raw
    ]


class CustomSkillStore:
    """Persistent registry of user-defined / taught composable multi-embodiment skills."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or (Path(__file__).resolve().parent.parent / "data" / "custom_skills.json")
        self._skills: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._skills = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            self._skills = {}

    def _persist(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self._skills, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _slug(name: str) -> str:
        s = re.sub(r"[\s/\\:]+", "_", str(name).strip().lower())
        return s.strip("_") or f"custom_{int(time.time())}"

    def save(
        self,
        name: str,
        skills: List[Dict[str, Any]],
        description: str = "",
        aliases: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("技能名称不能为空")
        if not isinstance(skills, list) or not skills:
            raise ValueError("技能步骤列表不能为空")
        key = self._slug(clean_name)
        alias_list = [clean_name]
        for a in (aliases or []):
            sa = str(a).strip()
            if sa and sa not in alias_list:
                alias_list.append(sa)
        entry = {
            "id": key,
            "name": clean_name,
            "description": description or f"用户自定义组合动作「{clean_name}」（共 {len(skills)} 步）",
            "aliases": alias_list,
            "skills": list(skills),
            "created_at": round(time.time(), 2),
        }
        self._skills[key] = entry
        self._persist()
        return entry

    def delete(self, name_or_id: str) -> bool:
        key = self._slug(name_or_id)
        if key in self._skills:
            del self._skills[key]
            self._persist()
            return True
        for k, v in list(self._skills.items()):
            if str(v.get("name", "")).lower() == str(name_or_id).strip().lower():
                del self._skills[k]
                self._persist()
                return True
        return False

    def get(self, name_or_id: str) -> Optional[Dict[str, Any]]:
        key = self._slug(name_or_id)
        if key in self._skills:
            return self._skills[key]
        low = str(name_or_id).strip().lower()
        for v in self._skills.values():
            if low == str(v.get("name", "")).lower() or any(low == str(a).lower() for a in v.get("aliases", [])):
                return v
        return None

    def match_utterance(self, text: str) -> Optional[Dict[str, Any]]:
        """Find a saved custom skill referenced inside a user utterance."""
        low = str(text or "").strip().lower()
        if not low or not self._skills:
            return None
        # Do not match inside a save/define/delete meta-command
        if any(k in low for k in ("保存为", "存为技能", "记住这个动作", "删除技能", "save skill", "delete skill")):
            return None
        best: Optional[Tuple[int, Dict[str, Any]]] = None
        for entry in self._skills.values():
            for alias in entry.get("aliases", []) + [entry.get("name", ""), entry.get("id", "")]:
                al = str(alias).strip().lower()
                if len(al) >= 2 and al in low:
                    if best is None or len(al) > best[0]:
                        best = (len(al), entry)
        return best[1] if best is not None else None

    def list_all(self) -> List[Dict[str, Any]]:
        return list(self._skills.values())


# ==============================================================================
# Zero-Key Bilingual Open-Ended Motion NLP Compiler Helpers
# ==============================================================================

_SHAPE_KEYWORDS: List[Tuple[str, List[str]]] = [
    ("heart", ["爱心", "心形", "画心", "比心轨迹", "heart"]),
    ("star", ["五角星", "星星", "星形", "star", "pentagram"]),
    ("figure8", ["8字", "八字", "无穷大", "∞", "figure 8", "figure-8", "figure8", "infinity"]),
    ("spiral", ["螺旋", "盘旋", "spiral", "helix"]),
    ("triangle", ["三角形", "三角", "triangle"]),
    ("square", ["正方形", "方形", "方块轨迹", "画框", "四方形", "矩形", "square", "rectangle"]),
    ("zigzag", ["折线", "z字", "之字", "锯齿", "zigzag"]),
    ("arc", ["弧线", "彩虹", "半圆", "拱形", "arc", "rainbow"]),
    ("circle", ["画圆", "圆圈", "画个圆", "画一个圆", "转一圈", "转圈", "绕圈", "circle"]),
    ("scan_table", ["扫描桌面", "全桌扫描", "巡视桌面", "巡检桌面", "scan table", "sweep table"]),
    ("wave", ["挥手", "招手", "打招呼", "摆手", "wave", "salute"]),
    ("nod", ["点头", "鞠躬", "点点头", "nod", "bow"]),
    ("shake", ["摇晃", "摇一摇", "晃一晃", "晃动", "抖一抖", "搅拌", "shake", "stir", "wiggle"]),
]

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def parse_distance_m(text: str, default_m: float = 0.10) -> float:
    """Extract a physical distance in meters from ZH/EN text (cm, mm, m, 厘米, 毫米, 公分, 米)."""
    low = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:cm|厘米|公分)", low)
    if m:
        return _clamp(float(m.group(1)) / 100.0, 0.02, 0.35)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:mm|毫米)", low)
    if m:
        return _clamp(float(m.group(1)) / 1000.0, 0.02, 0.35)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m|米)(?!m)", low)
    if m:
        return _clamp(float(m.group(1)), 0.02, 0.35)
    return default_m


def parse_repeat_count(text: str, default_n: int = 1) -> int:
    m = re.search(r"(\d+)\s*(?:圈|次|下|遍|times|laps|rounds)", text.lower())
    if m:
        return max(1, min(4, int(m.group(1))))
    m_cn = re.search(r"([一二两三四五])\s*(?:圈|次|下|遍)", text)
    if m_cn and m_cn.group(1) in _CN_NUM:
        return max(1, min(4, _CN_NUM[m_cn.group(1)]))
    return default_n


def parse_xyz_coords(text: str) -> Optional[List[float]]:
    """Parse explicit 2D or 3D numeric coordinates like '(0.15, 0.1, 0.25)' or 'x=0.1 y=-0.1 z=0.2'."""
    m3 = re.search(
        r"[\(（\[]\s*([+-]?\d+(?:\.\d+)?)\s*[,，\s]+\s*([+-]?\d+(?:\.\d+)?)\s*[,，\s]+\s*([+-]?\d+(?:\.\d+)?)\s*[\)）\]]",
        text,
    )
    if m3:
        return [float(m3.group(1)), float(m3.group(2)), float(m3.group(3))]
    m2 = re.search(
        r"[\(（\[]\s*([+-]?\d+(?:\.\d+)?)\s*[,，\s]+\s*([+-]?\d+(?:\.\d+)?)\s*[\)）\]]",
        text,
    )
    if m2:
        return [float(m2.group(1)), float(m2.group(2))]
    # Named axis form: x=0.1 y=0.05 z=0.25
    mx = re.search(r"\bx\s*[=:：]\s*([+-]?\d+(?:\.\d+)?)", text.lower())
    my = re.search(r"\by\s*[=:：]\s*([+-]?\d+(?:\.\d+)?)", text.lower())
    mz = re.search(r"\bz\s*[=:：]\s*([+-]?\d+(?:\.\d+)?)", text.lower())
    if mx and my:
        if mz:
            return [float(mx.group(1)), float(my.group(1)), float(mz.group(1))]
        return [float(mx.group(1)), float(my.group(1))]
    return None


def parse_direction_vector(text: str, dist_m: float = 0.10) -> Optional[List[float]]:
    """Extract a 3D directional delta vector from ZH/EN directional words."""
    low = text.lower()
    dx = dy = dz = 0.0
    hit = False
    if any(k in low for k in ("向右", "往右", "右边", "右侧", "to the right", "right")):
        dx += dist_m
        hit = True
    if any(k in low for k in ("向左", "往左", "左边", "左侧", "to the left", "left")):
        dx -= dist_m
        hit = True
    if any(k in low for k in ("向前", "往前", "前面", "前方", "forward", "front")):
        dy += dist_m
        hit = True
    if any(k in low for k in ("向后", "往后", "后面", "后方", "backward", "back", "behind")):
        dy -= dist_m
        hit = True
    if any(k in low for k in ("向上", "往上", "抬高", "升高", "上方", "上面", "up", "higher", "above")):
        dz += dist_m
        hit = True
    if any(k in low for k in ("向下", "往下", "降低", "下降", "下方", "down", "lower")):
        dz -= dist_m
        hit = True
    return [round(dx, 4), round(dy, 4), round(dz, 4)] if hit else None


def detect_shape_keyword(text: str) -> Optional[str]:
    low = text.lower()
    for shape_id, kws in _SHAPE_KEYWORDS:
        if any(k in low for k in kws):
            return shape_id
    return None


def parse_save_skill_name(text: str) -> Optional[str]:
    """Detect user requests like '把刚才的动作保存为 迎宾舞' or 'save skill my_dance'."""
    patterns = [
        r"(?:保存为|存为|命名为|记作|保存成)\s*(?:技能|动作|自定义技能)?\s*[「《\"'【]?\s*([^\s「」《》\"'【】，,。！!]{1,24})",
        r"(?:记住这个动作|保存这个动作|保存刚才的动作|保存刚才动作)(?:叫|叫做|为|成)?\s*[「《\"'【]?\s*([^\s「」《》\"'【】，,。！!]{1,24})",
        r"\bsave\s+(?:last\s+)?(?:action|motion|skill)\s+(?:as|named)\s+[\"']?([a-zA-Z0-9_\-\u4e00-\u9fff]{1,24})",
    ]
    for pat in patterns:
        m = re.search(pat, text.strip(), flags=re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None
