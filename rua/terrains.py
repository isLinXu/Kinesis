"""Multi-Terrain & Real-World Embodied Simulation Environment Engine for Kinesis.

Provides 6 physically-backed, analytically synchronized simulation worlds so that
Python locomotion physics (Unitree Go2 12-DOF & Microduck 15-DOF) and Three.js
WebGL2 PBR terrain geometry share the EXACT same heightfield h(x, y), surface
normals, obstacles, and safety geofences:

  1. optical_lab          — Precision M6 Optical Manipulation Table + Lab Floor
  2. outdoor_stairs_ramp  — Outdoor Concrete 4-Step Staircase & 15-deg Ramp Parkour
  3. rough_rocks_gravel   — Off-Road Rocky & Uneven Gravel Terrain Heightfield
  4. warehouse_logistics  — Industrial Logistics Warehouse Floor, Racks & Cable Bump
  5. home_kitchen         — Domestic Warm Oak Kitchen Island + Hardwood Living Floor
  6. park_grass_lawn      — Sunlit Urban Park Rolling Grass Lawn & Stepping Stones
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = _clamp((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class EnvironmentSpec:
    env_id: str
    name_zh: str
    name_en: str
    category: str  # "tabletop_lab" | "locomotion_arena"
    description_zh: str
    friction: float
    table_visible: bool
    arm_visible: bool
    floor_z: float
    quad_home_pos: List[float]
    quad_home_yaw: float
    quad_bounds_x: Tuple[float, float]
    quad_bounds_y: Tuple[float, float]
    duck_home_pos: List[float]
    duck_home_yaw: float
    duck_bounds_x: Tuple[float, float]
    duck_bounds_y: Tuple[float, float]
    camera_preset: Dict[str, List[float]]
    obstacles_xy: List[Dict[str, float]] = field(default_factory=list)


ENVIRONMENTS: Dict[str, EnvironmentSpec] = {
    "optical_lab": EnvironmentSpec(
        env_id="optical_lab",
        name_zh="精密光学实验台",
        name_en="Optical Manipulation Lab",
        category="tabletop_lab",
        description_zh="M6 螺纹光学台面（Franka 机械臂 + 灵巧手 + Microduck）与实验地面（宇树 Go2 巡检待命）",
        friction=0.85,
        table_visible=True,
        arm_visible=True,
        floor_z=-0.74,
        quad_home_pos=[0.96, -0.28, -0.74],
        quad_home_yaw=2.28,
        quad_bounds_x=(-2.35, 2.35),
        quad_bounds_y=(-1.85, 2.15),
        duck_home_pos=[-0.36, 0.14, 0.0],
        duck_home_yaw=-0.35,
        duck_bounds_x=(-0.45, 0.45),
        duck_bounds_y=(-0.24, 0.24),
        camera_preset={"pos": [1.05, 0.86, -1.24], "target": [0.12, 0.08, -0.04]},
        obstacles_xy=[{"x": 0.0, "y": -0.08, "hx": 0.72, "hy": 0.56}],  # Table footprint for floor Go2
    ),
    "outdoor_stairs_ramp": EnvironmentSpec(
        env_id="outdoor_stairs_ramp",
        name_zh="户外台阶与斜坡测试场",
        name_en="Outdoor Stairs & Ramp Parkour",
        category="locomotion_arena",
        description_zh="4 级真实混凝土台阶（0.32m 平台）+ 15° 坡道，支持宇树 Go2 自主爬楼梯与 Microduck 双足越障",
        friction=0.90,
        table_visible=False,
        arm_visible=False,
        floor_z=0.0,
        quad_home_pos=[-0.42, 0.0, 0.0],
        quad_home_yaw=0.0,
        quad_bounds_x=(-2.35, 2.10),
        quad_bounds_y=(-1.95, 1.95),
        duck_home_pos=[-0.62, 0.78, 0.0],
        duck_home_yaw=-0.42,
        duck_bounds_x=(-2.20, 1.95),
        duck_bounds_y=(-1.85, 1.85),
        camera_preset={"pos": [-1.25, 1.48, 2.15], "target": [0.35, 0.18, 0.15]},
    ),
    "rough_rocks_gravel": EnvironmentSpec(
        env_id="rough_rocks_gravel",
        name_zh="野外崎岖碎石与沙地",
        name_en="Off-Road Rocky & Gravel Terrain",
        category="locomotion_arena",
        description_zh="连续解析起伏砾石地形与岩丘，实时检验四足全地形 IMU 姿态自稳与四足独立触地",
        friction=0.72,
        table_visible=False,
        arm_visible=False,
        floor_z=0.0,
        quad_home_pos=[-0.45, -0.05, 0.0],
        quad_home_yaw=0.18,
        quad_bounds_x=(-2.25, 2.25),
        quad_bounds_y=(-2.05, 2.05),
        duck_home_pos=[-0.95, 0.72, 0.0],
        duck_home_yaw=-0.35,
        duck_bounds_x=(-2.10, 2.10),
        duck_bounds_y=(-1.90, 1.90),
        camera_preset={"pos": [-1.55, 1.38, 1.95], "target": [0.15, 0.14, -0.05]},
    ),
    "warehouse_logistics": EnvironmentSpec(
        env_id="warehouse_logistics",
        name_zh="工业物流仓储车间",
        name_en="Industrial Logistics Warehouse",
        category="locomotion_arena",
        description_zh="环氧地坪通道、线槽减速带、重型货架与木托盘货箱，适配宇树 Go2 工业巡检与多机协同",
        friction=0.78,
        table_visible=False,
        arm_visible=False,
        floor_z=0.0,
        quad_home_pos=[-0.65, 0.0, 0.0],
        quad_home_yaw=0.0,
        quad_bounds_x=(-2.30, 2.30),
        quad_bounds_y=(-1.30, 1.30),
        duck_home_pos=[-0.95, 0.65, 0.0],
        duck_home_yaw=-0.32,
        duck_bounds_x=(-2.15, 2.15),
        duck_bounds_y=(-1.20, 1.20),
        camera_preset={"pos": [-1.75, 1.45, 1.75], "target": [0.25, 0.25, 0.0]},
        obstacles_xy=[
            {"x": 0.95, "y": 1.65, "hx": 0.75, "hy": 0.42},
            {"x": -0.85, "y": 1.65, "hx": 0.75, "hy": 0.42},
            {"x": 1.35, "y": -1.58, "hx": 0.50, "hy": 0.40},
        ],
    ),
    "home_kitchen": EnvironmentSpec(
        env_id="home_kitchen",
        name_zh="居家实木厨房与客厅",
        name_en="Home Oak Kitchen & Living Room",
        category="tabletop_lab",
        description_zh="暖木厨房中岛台（Franka 机械臂 + Microduck）+ 实木客厅地毯（宇树 Go2 居家陪伴巡游）",
        friction=0.82,
        table_visible=True,
        arm_visible=True,
        floor_z=-0.74,
        quad_home_pos=[0.98, -0.26, -0.74],
        quad_home_yaw=2.28,
        quad_bounds_x=(-2.35, 2.35),
        quad_bounds_y=(-1.85, 2.15),
        duck_home_pos=[-0.36, 0.14, 0.0],
        duck_home_yaw=-0.35,
        duck_bounds_x=(-0.45, 0.45),
        duck_bounds_y=(-0.24, 0.24),
        camera_preset={"pos": [1.08, 0.88, -1.26], "target": [0.14, 0.08, -0.04]},
        obstacles_xy=[{"x": 0.0, "y": -0.08, "hx": 0.72, "hy": 0.56}],
    ),
    "park_grass_lawn": EnvironmentSpec(
        env_id="park_grass_lawn",
        name_zh="城市草坪公园",
        name_en="Urban Park Grass Lawn",
        category="locomotion_arena",
        description_zh="日光缓坡草坪、园林汀步石与木栈道标识，面向户外四足小跑与微型双足伴随演示",
        friction=0.88,
        table_visible=False,
        arm_visible=False,
        floor_z=0.0,
        quad_home_pos=[-0.40, -0.10, 0.0],
        quad_home_yaw=0.12,
        quad_bounds_x=(-2.35, 2.35),
        quad_bounds_y=(-2.10, 2.10),
        duck_home_pos=[-0.88, 0.65, 0.0],
        duck_home_yaw=-0.38,
        duck_bounds_x=(-2.15, 2.15),
        duck_bounds_y=(-1.95, 1.95),
        camera_preset={"pos": [-1.50, 1.35, 1.88], "target": [0.15, 0.16, 0.0]},
    ),
}

ENVIRONMENT_ALIASES: Dict[str, str] = {
    "optical_lab": "optical_lab",
    "lab": "optical_lab",
    "table": "optical_lab",
    "outdoor_stairs_ramp": "outdoor_stairs_ramp",
    "stairs": "outdoor_stairs_ramp",
    "ramp": "outdoor_stairs_ramp",
    "parkour": "outdoor_stairs_ramp",
    "rough_rocks_gravel": "rough_rocks_gravel",
    "rocks": "rough_rocks_gravel",
    "rough": "rough_rocks_gravel",
    "gravel": "rough_rocks_gravel",
    "warehouse_logistics": "warehouse_logistics",
    "warehouse": "warehouse_logistics",
    "industrial": "warehouse_logistics",
    "industrial_cell": "warehouse_logistics",
    "home_kitchen": "home_kitchen",
    "oak_kitchen": "home_kitchen",
    "kitchen": "home_kitchen",
    "home": "home_kitchen",
    "park_grass_lawn": "park_grass_lawn",
    "park": "park_grass_lawn",
    "grass": "park_grass_lawn",
    "lawn": "park_grass_lawn",
}

# Shared boulder mounds for rough_rocks_gravel (identical coordinates in Python & Three.js!)
ROUGH_ROCK_MOUNDS: List[Tuple[float, float, float, float]] = [
    # (cx, cy, height_m, radius_m)
    (0.65, 0.35, 0.145, 0.42),
    (1.18, -0.58, 0.165, 0.48),
    (-0.22, -0.92, 0.125, 0.38),
    (0.15, 1.08, 0.135, 0.44),
    (1.55, 0.62, 0.155, 0.46),
]

# Shared stepping stones for park_grass_lawn
PARK_STEPPING_STONES: List[Tuple[float, float, float, float]] = [
    # (cx, cy, rx, ry)
    (-0.85, -0.18, 0.22, 0.17),
    (-0.25, -0.05, 0.23, 0.18),
    (0.35, 0.12, 0.22, 0.18),
    (0.95, 0.22, 0.24, 0.18),
    (1.52, 0.15, 0.22, 0.17),
]


class TerrainEnvironmentManager:
    """Manages active embodied simulation terrain and exact shared heightfield queries."""

    def __init__(self, initial_env: str = "optical_lab") -> None:
        self.active_env_id: str = initial_env if initial_env in ENVIRONMENTS else "optical_lab"

    @property
    def spec(self) -> EnvironmentSpec:
        return ENVIRONMENTS[self.active_env_id]

    def set_environment(self, env_id: str) -> Dict[str, Any]:
        key = ENVIRONMENT_ALIASES.get(str(env_id).strip().lower())
        if not key or key not in ENVIRONMENTS:
            return {
                "ok": False,
                "error": f"Unknown environment '{env_id}'. Supported: {list(ENVIRONMENTS.keys())}",
            }
        self.active_env_id = key
        return {"ok": True, "environment": self.snapshot()}

    def height_at(self, x: float, y: float, channel: str = "quadruped") -> float:
        """Exact shared surface elevation z(x, y) in meters (native Z-up world frame)."""
        env = self.active_env_id
        if env in ("optical_lab", "home_kitchen"):
            # Tabletop robots stay on the z=0.0 optical/kitchen table; floor quadrupeds walk on z=-0.74
            return 0.0 if channel == "desktop_robot" else -0.74

        if env == "outdoor_stairs_ramp":
            # 4-step staircase along +X (y in [-0.62, 0.62]) + 15-deg ramp (y in [-1.62, -0.68]) + upper deck
            if -0.62 <= y <= 0.62:
                if 0.30 <= x < 0.62:
                    return 0.08
                if 0.62 <= x < 0.94:
                    return 0.16
                if 0.94 <= x < 1.26:
                    return 0.24
                if 1.26 <= x <= 2.12:
                    return 0.32
            if -1.62 <= y <= -0.68:
                if 0.10 <= x <= 1.26:
                    t = (x - 0.10) / (1.26 - 0.10)
                    return 0.32 * _clamp(t, 0.0, 1.0)
                if 1.26 < x <= 2.12:
                    return 0.32
            # Upper connecting deck bridge between stairs and ramp
            if -1.62 <= y <= 0.62 and 1.26 <= x <= 2.12:
                return 0.32
            return 0.0

        if env == "rough_rocks_gravel":
            # Fade gently to 0 near outer arena boundary so edges remain seamless
            r = math.hypot(x, y)
            env_fade = 1.0 - _smoothstep(2.2, 2.9, r)
            # Gentle rolling gravel swells
            h = (
                0.068 * math.sin(1.25 * x + 0.35) * math.cos(1.10 * y - 0.25)
                + 0.036 * math.sin(2.35 * x - 1.65 * y)
                + 0.022 * math.cos(3.0 * y + 0.7)
            )
            # Add smooth flat-ish boulder mounds
            for cx, cy, mh, mr in ROUGH_ROCK_MOUNDS:
                d2 = (x - cx) ** 2 + (y - cy) ** 2
                h += mh * math.exp(-d2 / (mr * mr))
            return max(-0.02, h * env_fade)

        if env == "warehouse_logistics":
            # Flat epoxy industrial floor + low yellow/black cable speed bump at x=0.55
            if abs(x - 0.55) < 0.16 and abs(y) < 1.35:
                u = abs(x - 0.55) / 0.16
                return 0.036 * (1.0 - u * u)
            return 0.0

        if env == "park_grass_lawn":
            r = math.hypot(x, y)
            env_fade = 1.0 - _smoothstep(2.3, 3.0, r)
            h = (
                0.055 * math.sin(0.85 * x + 0.2) * math.cos(0.75 * y - 0.15)
                + 0.022 * math.cos(1.55 * x + 1.05 * y)
            ) * env_fade
            # Slightly raised flat stone pavers along garden path
            for cx, cy, rx, ry in PARK_STEPPING_STONES:
                if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0:
                    return h + 0.024
            return h

        return 0.0

    def height_and_normal(
        self,
        x: float,
        y: float,
        channel: str = "quadruped",
        eps: float = 0.06,
    ) -> Tuple[float, Tuple[float, float, float]]:
        """Return elevation h(x, y) and unit surface normal (nx, ny, nz)."""
        h = self.height_at(x, y, channel=channel)
        hx = (self.height_at(x + eps, y, channel=channel) - self.height_at(x - eps, y, channel=channel)) / (2.0 * eps)
        hy = (self.height_at(x, y + eps, channel=channel) - self.height_at(x, y - eps, channel=channel)) / (2.0 * eps)
        # Clamp extreme step-edge gradients so robot chassis tilts smoothly rather than snapping 80 deg
        hx = _clamp(hx, -0.55, 0.55)
        hy = _clamp(hy, -0.55, 0.55)
        inv = 1.0 / math.sqrt(hx * hx + hy * hy + 1.0)
        return h, (-hx * inv, -hy * inv, inv)

    def resolve_obstacles(self, x: float, y: float, radius: float = 0.28) -> Tuple[float, float]:
        """Keep quadruped / mobile robot outside solid static footprints (e.g. lab table or racks)."""
        sp = self.spec
        rx = _clamp(x, sp.quad_bounds_x[0], sp.quad_bounds_x[1])
        ry = _clamp(y, sp.quad_bounds_y[0], sp.quad_bounds_y[1])
        for ob in sp.obstacles_xy:
            ox, oy, hx, hy = ob["x"], ob["y"], ob["hx"] + radius, ob["hy"] + radius
            dx, dy = rx - ox, ry - oy
            if abs(dx) < hx and abs(dy) < hy:
                pen_x = hx - abs(dx)
                pen_y = hy - abs(dy)
                if pen_x < pen_y:
                    rx = ox + (hx if dx >= 0 else -hx)
                else:
                    ry = oy + (hy if dy >= 0 else -hy)
        return rx, ry

    def catalog(self) -> List[Dict[str, Any]]:
        out = []
        for sp in ENVIRONMENTS.values():
            out.append(
                {
                    "id": sp.env_id,
                    "name_zh": sp.name_zh,
                    "name_en": sp.name_en,
                    "category": sp.category,
                    "description_zh": sp.description_zh,
                    "friction": sp.friction,
                    "table_visible": sp.table_visible,
                    "arm_visible": sp.arm_visible,
                    "floor_z": sp.floor_z,
                    "camera_preset": sp.camera_preset,
                }
            )
        return out

    def snapshot(self) -> Dict[str, Any]:
        sp = self.spec
        return {
            "active_env": sp.env_id,
            "name_zh": sp.name_zh,
            "name_en": sp.name_en,
            "category": sp.category,
            "description_zh": sp.description_zh,
            "friction": sp.friction,
            "table_visible": sp.table_visible,
            "arm_visible": sp.arm_visible,
            "floor_z": sp.floor_z,
            "camera_preset": sp.camera_preset,
            "available": self.catalog(),
        }
