"""Dual-Speed Embodied Agent v2 (Fast Loop System 1 + Slow Loop System 2).

Kinesis RUA v2 unifies:
  1. Multi-Embodiment & Multi-Terrain Orchestration (Franka Arm + DexHand + Microduck + Unitree Go2 + 6 Terrains)
  2. Semantic, Spatial, Anaphoric, Property & Negation Grounding via EmbodiedGrounder
  3. Pre-Condition Auto-Repair (safe setdown before switching objects, active memory priors, fragile force/speed guard)
  4. JEPA Pre-Execution Safety Gate (hypothetical CEM rollout screening + obstacle yield + risk-adaptive speed damping)
  5. Closed-Loop Post-Condition Verification & Autonomous Root-Cause Recovery
"""

from __future__ import annotations

import math
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from .skills import default_engine
from .verification import goal_for
from .config import AgentConfig
from .embodiment import ActionCommand, SimTabletopAdapter
from .grounding import EmbodiedGrounder
from .jepa import ActionConditionedJEPA
from .llm_bridge import OpenAICompatibleBridge
from .memory import EmbodiedMemory
from .motion_composer import (
    CustomSkillStore,
    detect_shape_keyword,
    generate_shape_waypoints,
    parse_direction_vector,
    parse_distance_m,
    parse_repeat_count,
    parse_save_skill_name,
    parse_xyz_coords,
    sanitize_waypoints,
)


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
    {
        "name": "execute_trajectory",
        "description": "Open-ended 3D Cartesian keyframe trajectory executor guarded by JEPA CEM MPC + CBF safety filter (supports ANY novel arm motion).",
        "args": {"label": "string", "waypoints": "list[{pos, gripper?, tilt?, hold_s?, speed?, push_contact?}]", "relative": "optional_bool", "repeat": "optional_int"},
        "loop": "slow+jepa+cbf",
    },
    {
        "name": "move_to_pose",
        "description": "Move Franka end-effector to any exact 3D coordinate, relative displacement (cm/m), or object-relative offset.",
        "args": {"pos": "optional_vec3", "delta": "optional_vec3", "relative_to_obj": "optional_obj_id", "offset": "optional_vec3", "tilt": "optional_float", "gripper": "optional_float"},
        "loop": "fast+jepa+cbf",
    },
    {
        "name": "place_at_pos",
        "description": "Pick any object (or place currently held object) onto ANY arbitrary open tabletop coordinate or spatial relation (not limited to preset zones).",
        "args": {"obj_id": "optional_obj_id", "pos": "vec2_or_vec3", "label": "optional_string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "push_object",
        "description": "Non-prehensile physical pushing/sliding of an object in any direction or toward a target coordinate/zone.",
        "args": {"obj_id": "string", "direction": "optional_vec2_or_str", "target_pos": "optional_vec2", "zone_id": "optional_zone_id", "distance_m": "optional_float"},
        "loop": "slow+jepa+contact",
    },
    {
        "name": "draw_shape",
        "description": "Synthesize & execute parametric 3D shapes or expressive gestures (circle, square, triangle, figure8, heart, star, spiral, zigzag, arc, wave, nod, shake, orbit, tap, scan_table).",
        "args": {"shape": "string", "center": "optional_vec3", "around_obj_id": "optional_obj_id", "radius": "optional_float", "plane": "optional_xy_xz_yz", "repeat": "optional_int", "hold_obj_id": "optional_obj_id"},
        "loop": "slow+jepa+cbf",
    },
    {
        "name": "swap_objects",
        "description": "Safely swap the 3D tabletop positions of two objects using an automatic collision-free staging spot.",
        "args": {"obj_a": "string", "obj_b": "string"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "arrange_line",
        "description": "Choreograph multiple objects into a clean line, column, or circular formation across the tabletop.",
        "args": {"obj_ids": "optional_list[string]", "formation": "optional_line_column_circle", "spacing": "optional_float"},
        "loop": "slow+jepa+verify",
    },
    {
        "name": "save_custom_skill",
        "description": "Save the last executed or provided multi-step skill program as a reusable named custom skill.",
        "args": {"name": "string", "description": "optional_string", "skills": "optional_list[skill]"},
        "loop": "slow+memory",
    },
    {
        "name": "run_custom_skill",
        "description": "Replay any previously saved user-taught custom skill by name.",
        "args": {"name": "string"},
        "loop": "slow+jepa+dal",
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
    "点赞", "竖大拇指", "大拇指", "摇滚", "比6", "比个6", "手指比心", "弹钢琴", "波浪指", "比数字",
    "thumbs up", "rock on", "piano wave", "count ",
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
    skill_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    verify_ticks: int = 0
    stable_ticks: int = 0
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
            "skill_id": self.skill_id,
            "name": self.name,
            "args": self.args,
            "description": self.description,
            "embodiment": self.embodiment,
            "phase": self.phase,
            "retries": self.retries,
            "verify_attempts": self.verify_attempts,
            "verify_ticks": self.verify_ticks,
            "stable_ticks": self.stable_ticks,
            "gentle_mode": self.gentle_mode,
            "speed_scale": round(self.speed_scale, 2),
            "grounding_note": self.grounding_note,
            "postcondition_verified": self.postcondition_verified,
            "failure_reason": self.failure_reason,
            "target_ee": [round(v, 3) for v in self.target_ee],
        }


@dataclass
class TrackedObjectState:
    """Kalman-filtered 3D object state with occlusion persistence & label-swap outlier gating."""

    obj_id: str
    name_zh: str
    name_en: str
    aliases: List[str]
    color_name: str
    hex_color: str
    shape: str
    pos: List[float]
    vel: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 0.036
    height: float = 0.075
    mass: float = 0.30
    fragile: bool = False
    grasped: bool = False
    zone: Optional[str] = None
    # Kalman & robustness telemetry
    pos_var: float = 0.0009
    visible: bool = False
    seen_count: int = 0
    missing_ticks: int = 0
    outlier_pos: Optional[List[float]] = None
    outlier_streak: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.obj_id,
            "name_zh": self.name_zh,
            "name_en": self.name_en,
            "color_name": self.color_name,
            "hex_color": self.hex_color,
            "shape": self.shape,
            "pos": [round(v, 4) for v in self.pos],
            "vel": [round(v, 4) for v in self.vel],
            "radius": self.radius,
            "height": self.height,
            "mass": self.mass,
            "fragile": self.fragile,
            "grasped": self.grasped,
            "zone": self.zone,
            "visible": self.visible,
            "missing_ticks": self.missing_ticks,
            "outlier_streak": self.outlier_streak,
        }


@dataclass
class TrackedObstacleState:
    """Alpha-Beta velocity estimator + short-horizon blindness memory for dynamic obstacles."""

    active: bool = False
    pos: List[float] = field(default_factory=lambda: [0.05, 0.04, 0.16])
    vel: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 0.075
    label: str = "动态障碍 / 人类手部侵入"
    seen_ticks: int = 0
    blind_ticks: int = 0
    max_blind_ticks: int = 12  # 0.48s at 25Hz blindness persistence
    last_raw_pos: Optional[List[float]] = None
    last_raw_sim_time: float = -1.0

    def effective_radius(self) -> float:
        return self.radius + min(0.078, 0.009 * self.blind_ticks)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active": self.active,
            "pos": [round(v, 4) for v in self.pos],
            "vel": [round(v, 4) for v in self.vel],
            "radius": round(self.effective_radius(), 4),
            "label": self.label,
            "blind_ticks": self.blind_ticks,
        }


class _TrackedEnvView:
    """Lightweight read-only view exposing Kalman-persisted objects to EmbodiedGrounder."""

    def __init__(self, base_env: Any, tracked_objects: Dict[str, TrackedObjectState]) -> None:
        self._base = base_env
        self.objects = tracked_objects
        self.zones = base_env.zones

    @property
    def held_object_id(self) -> Optional[str]:
        return self._base.held_object_id

    def resolve_zone(self, text: str) -> Any:
        return self._base.resolve_zone(text)

    def resolve_object(self, text: str) -> Optional[TrackedObjectState]:
        low = text.lower()
        for obj in self.objects.values():
            for alias in obj.aliases:
                if alias.lower() in low:
                    return obj
        return None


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
        self.observe = env.get_observation
        self.on_arm_stop: Callable[[], None] = lambda: None
        self.hardware_fault: Callable[[], str] = lambda: ""
        self.on_control_event = lambda *args: None
        self.on_verification = lambda *args: None
        self.on_recovery = lambda *args: None
        self.on_failure = lambda *args: None
        self.skills = default_engine()
        self.intent_revision = 0
        self.paused = False
        self.awaiting_arm_resume = False
        self.jepa = jepa
        self.memory = memory
        self.llm = llm_bridge
        self.dexhand = dexhand
        self.desktop_robot = desktop_robot
        self.quadruped = quadruped
        self.terrain = terrain
        self.on_env_change = on_env_change
        self.models = models
        self.cameras: Any = None

        self.active_task: Optional[SkillTask] = None
        self.executing_task: Optional[SkillTask] = None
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
            "unknown_checks": 0,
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

        # P0: Kalman 3D object tracker + velocity-extrapolated obstacle tracker (with blindness memory)
        self._obj_tracks: Dict[str, TrackedObjectState] = {}
        self._obs_track: TrackedObstacleState = TrackedObstacleState()
        self._last_held_id: Optional[str] = None
        self._slip_grace_ticks: Dict[str, int] = {}
        self._last_track_sim_time: float = -1.0
        self._perception_stats: Dict[str, int] = {
            "kalman_updates": 0,
            "occlusion_holds": 0,
            "outliers_rejected": 0,
            "obstacle_blind_holds": 0,
            "cbf_interventions": 0,
            "zone_evictions": 0,
        }
        self.custom_skills = CustomSkillStore()
        self.last_executed_program: List[Dict[str, Any]] = []
        self._seed_object_catalog()

    def bind_embodiments(
        self,
        dexhand: Any = None,
        desktop_robot: Any = None,
        quadruped: Any = None,
        terrain: Any = None,
        on_env_change: Optional[Callable[[str], Dict[str, Any]]] = None,
        models: Any = None,
        cameras: Any = None,
    ) -> None:
        """Bind multi-embodiment, camera & model handles after runtime construction."""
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
        if cameras is not None:
            self.cameras = cameras

    @property
    def motion_blocked(self) -> bool:
        return bool(self.paused or self.env.estop_active or self.hardware_fault() or self.awaiting_arm_resume)

    def invalidate_plans(self) -> int:
        # Runs on the runtime event loop. Never reuse a revision across a reset.
        self.intent_revision += 1
        self.on_control_event("revision", self.intent_revision)
        return self.intent_revision

    def reset(self) -> None:
        self.invalidate_plans()
        self.executing_task = None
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
            "unknown_checks": 0,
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
        self._obj_tracks.clear()
        self._obs_track = TrackedObstacleState()
        self._last_held_id = None
        self._slip_grace_ticks.clear()
        self._last_track_sim_time = -1.0
        self._perception_stats = {
            "kalman_updates": 0,
            "occlusion_holds": 0,
            "outliers_rejected": 0,
            "obstacle_blind_holds": 0,
            "cbf_interventions": 0,
            "zone_evictions": 0,
        }
        self._seed_object_catalog()

    # ------------------------------------------------------------------
    # P0: Kalman 3D Object Tracker, Obstacle Velocity/Blindness Tracker &
    #     Multi-Embodiment (Microduck) Dynamic Obstacle + CBF Safety Filter
    # ------------------------------------------------------------------

    def _seed_object_catalog(self) -> None:
        """Seed metadata catalog from env.objects with seen_count=0 (poses initialized on first live observation)."""
        for oid, obj in self.env.objects.items():
            self._obj_tracks[oid] = TrackedObjectState(
                obj_id=obj.obj_id,
                name_zh=obj.name_zh,
                name_en=obj.name_en,
                aliases=list(obj.aliases),
                color_name=obj.color_name,
                hex_color=obj.hex_color,
                shape=obj.shape,
                pos=list(obj.pos),
                vel=list(obj.vel),
                radius=float(obj.radius),
                height=float(obj.height),
                mass=float(obj.mass),
                fragile=bool(obj.fragile),
                grasped=bool(obj.grasped),
                zone=obj.zone,
                pos_var=0.0012,
                visible=False,
                seen_count=0,
                missing_ticks=0,
            )

    def _infer_zone_from_pos(self, pos: List[float], height: float, grasped: bool) -> Optional[str]:
        if grasped or pos[2] > height * 0.5 + 0.09:
            return None
        for zid, z in self.env.zones.items():
            if z.contains(pos):
                return zid
        return None

    def _update_perception_tracks(self, obs: Dict[str, Any], dt: float = 0.04) -> None:
        """Update 3D Kalman object tracks & Alpha-Beta obstacle tracker with occlusion persistence."""
        sim_t = float(obs.get("sim_time", self.env.sim_time))
        held_id = obs.get("robot", {}).get("held_object")
        slip_ev = bool(obs.get("robot", {}).get("slip_event", False))
        just_released_id = self._last_held_id if (self._last_held_id and self._last_held_id != held_id) else None
        if just_released_id:
            self._slip_grace_ticks[just_released_id] = max(self._slip_grace_ticks.get(just_released_id, 0), 8)
        if slip_ev:
            for k in list(self._obj_tracks.keys()):
                self._slip_grace_ticks[k] = max(self._slip_grace_ticks.get(k, 0), 8)
        for k in list(self._slip_grace_ticks.keys()):
            if self._slip_grace_ticks[k] <= 0:
                self._slip_grace_ticks.pop(k, None)
            else:
                self._slip_grace_ticks[k] -= 1

        obs_objs = obs.get("objects", {}) or {}
        live_env_objs = self.env.objects

        # 1) Update visible objects with Kalman filtering + confirmed-displacement outlier gating
        # Measurement variance tuned for sigma ~ 1.5-3.5 cm camera noise; small process variance for stationary tabletop objects
        r_meas_xy = 0.00055
        q_proc_xy = 0.000018
        for oid, raw in obs_objs.items():
            meas_pos = [float(raw["pos"][0]), float(raw["pos"][1]), float(raw["pos"][2])]
            meas_grasped = bool(raw.get("grasped", oid == held_id))
            if oid not in self._obj_tracks:
                src_meta = live_env_objs.get(oid)
                self._obj_tracks[oid] = TrackedObjectState(
                    obj_id=oid,
                    name_zh=str(raw.get("name_zh", oid)),
                    name_en=str(raw.get("name_en", oid)),
                    aliases=list(src_meta.aliases) if src_meta is not None else [oid, str(raw.get("name_zh", oid))],
                    color_name=str(raw.get("color_name", "")),
                    hex_color=str(raw.get("hex_color", "#94a3b8")),
                    shape=str(raw.get("shape", "cube")),
                    pos=list(meas_pos),
                    radius=float(raw.get("radius", 0.036)),
                    height=float(raw.get("height", 0.075)),
                    mass=float(raw.get("mass", 0.30)),
                    fragile=bool(raw.get("fragile", False)),
                    grasped=meas_grasped,
                    zone=raw.get("zone"),
                    pos_var=0.0008,
                    visible=True,
                    seen_count=1,
                    missing_ticks=0,
                )
                continue

            tr = self._obj_tracks[oid]
            tr.visible = True
            tr.missing_ticks = 0
            tr.grasped = meas_grasped

            # Direct proprioceptive / initial / post-release / slip-grace snap (no outlier lag!)
            in_slip_grace = self._slip_grace_ticks.get(oid, 0) > 0
            if tr.seen_count == 0 or oid == held_id or oid == just_released_id or slip_ev or in_slip_grace:
                tr.pos = list(meas_pos)
                tr.vel = [0.0, 0.0, 0.0]
                tr.pos_var = 0.0006
                tr.seen_count += 1
                tr.outlier_pos = None
                tr.outlier_streak = 0
                if in_slip_grace and oid != held_id:
                    self._slip_grace_ticks[oid] = 0  # Re-locked on first visible post-slip frame!
                tr.zone = self._infer_zone_from_pos(tr.pos, tr.height, tr.grasped)
                self._perception_stats["kalman_updates"] += 1
                continue

            # Innovation outlier gate: rejects transient 4-9 tick label-swap teleports while
            # accepting persistent real physical moves after 10 consistent ticks (~0.40s).
            jump_xy = math.hypot(meas_pos[0] - tr.pos[0], meas_pos[1] - tr.pos[1])
            jump_z = abs(meas_pos[2] - tr.pos[2])
            if tr.seen_count >= 2 and (jump_xy > 0.095 or jump_z > 0.095):
                if tr.outlier_pos is not None and math.hypot(meas_pos[0] - tr.outlier_pos[0], meas_pos[1] - tr.outlier_pos[1]) < 0.075:
                    tr.outlier_streak += 1
                    # Running centroid of candidate new position
                    w_o = 1.0 / max(1, tr.outlier_streak)
                    tr.outlier_pos = [
                        tr.outlier_pos[i] * (1.0 - w_o) + meas_pos[i] * w_o for i in range(3)
                    ]
                else:
                    tr.outlier_pos = list(meas_pos)
                    tr.outlier_streak = 1

                if tr.outlier_streak >= 10:
                    # Confirmed persistent physical displacement (e.g. human disturbance!)
                    tr.pos = list(tr.outlier_pos)
                    tr.pos_var = 0.0007
                    tr.outlier_pos = None
                    tr.outlier_streak = 0
                    tr.seen_count += 1
                    tr.zone = self._infer_zone_from_pos(tr.pos, tr.height, tr.grasped)
                else:
                    self._perception_stats["outliers_rejected"] += 1
                continue

            # In-gate measurement: reset outlier counter & apply 3D scalar Kalman update
            tr.outlier_pos = None
            tr.outlier_streak = 0
            p_pred = tr.pos_var + q_proc_xy
            k_gain = p_pred / (p_pred + r_meas_xy)
            # Slightly faster convergence during first few frames after randomization
            if tr.seen_count < 6:
                k_gain = max(k_gain, 0.35)
            prev_p = list(tr.pos)
            tr.pos = [
                tr.pos[0] + k_gain * (meas_pos[0] - tr.pos[0]),
                tr.pos[1] + k_gain * (meas_pos[1] - tr.pos[1]),
                tr.pos[2] + min(0.55, k_gain * 1.35) * (meas_pos[2] - tr.pos[2]),
            ]
            tr.vel = [(tr.pos[i] - prev_p[i]) / max(dt, 1e-3) for i in range(3)]
            tr.pos_var = max(0.00004, (1.0 - k_gain) * p_pred)
            tr.seen_count += 1
            tr.zone = self._infer_zone_from_pos(tr.pos, tr.height, tr.grasped)
            self._perception_stats["kalman_updates"] += 1

        # 2) Persist missing / hard-occluded objects (ZERO KeyError crashes!)
        for oid, tr in self._obj_tracks.items():
            if oid not in obs_objs:
                tr.visible = False
                tr.missing_ticks += 1
                tr.pos_var = min(0.004, tr.pos_var + 0.00008)
                tr.grasped = (oid == held_id)
                if oid == held_id:
                    ee = obs.get("robot", {}).get("ee_pos", tr.pos)
                    tr.pos = [float(ee[0]), float(ee[1]), max(tr.height * 0.5, float(ee[2]) - tr.height * 0.12)]
                tr.zone = self._infer_zone_from_pos(tr.pos, tr.height, tr.grasped)
                self._perception_stats["occlusion_holds"] += 1

        # 3) Update Dynamic Obstacle Alpha-Beta Velocity Estimator + Short-Term Blindness Memory
        raw_obs = obs.get("obstacle", {}) or {}
        ot = self._obs_track
        if raw_obs.get("active"):
            rp = [float(raw_obs["pos"][0]), float(raw_obs["pos"][1]), float(raw_obs["pos"][2])]
            rr = float(raw_obs.get("radius", 0.075))
            rl = str(raw_obs.get("label", ot.label))
            if ot.active and ot.last_raw_pos is not None:
                dt_obs = max(dt, sim_t - ot.last_raw_sim_time) if ot.last_raw_sim_time >= 0.0 else dt
                dt_obs = min(0.60, max(0.02, dt_obs))
                jump_3d = math.sqrt(sum((rp[i] - ot.last_raw_pos[i]) ** 2 for i in range(3)))
                # Discontinuous >22cm jump in a single live tick signals a track switch / phantom FP:
                # reset velocity estimate cleanly so phantom spikes never poison real obstacle extrapolation!
                if ot.blind_ticks == 0 and dt_obs <= 0.12 and jump_3d > 0.22:
                    ot.pos = list(rp)
                    ot.vel = [0.0, 0.0, 0.0]
                    ot.seen_ticks = 1
                else:
                    v_raw = [
                        max(-1.25, min(1.25, (rp[i] - ot.last_raw_pos[i]) / dt_obs))
                        for i in range(3)
                    ]
                    # Predict & blend (fast adaptation to wall bounces or sudden velocity reversals)
                    p_pred = [ot.pos[i] + ot.vel[i] * dt for i in range(3)]
                    innov = math.hypot(rp[0] - p_pred[0], rp[1] - p_pred[1])
                    alpha_o = 0.80 if innov > 0.05 else 0.62
                    beta_o = 0.60 if innov > 0.05 else 0.42
                    ot.pos = [p_pred[i] + alpha_o * (rp[i] - p_pred[i]) for i in range(3)]
                    ot.vel = [ot.vel[i] + beta_o * (v_raw[i] - ot.vel[i]) for i in range(3)]
                    ot.seen_ticks += 1
            else:
                ot.pos = list(rp)
                ot.vel = [0.0, 0.0, 0.0]
                ot.seen_ticks = 1
            ot.active = True
            ot.radius = rr
            ot.label = rl
            ot.blind_ticks = 0
            ot.last_raw_pos = list(rp)
            ot.last_raw_sim_time = sim_t
        else:
            # Short-term blindness memory: require >=3 consistent ticks so 1-2 tick phantom FPs don't linger
            if ot.active and ot.seen_ticks >= 3 and ot.blind_ticks < ot.max_blind_ticks:
                ot.blind_ticks += 1
                self._perception_stats["obstacle_blind_holds"] += 1
                for i in range(3):
                    ot.pos[i] += ot.vel[i] * dt
                # Reflect velocity gently at corridor walls
                if ot.pos[0] < -0.36 or ot.pos[0] > 0.36:
                    ot.pos[0] = max(-0.36, min(0.36, ot.pos[0]))
                    ot.vel[0] *= -0.9
                if ot.pos[1] < -0.29 or ot.pos[1] > 0.29:
                    ot.pos[1] = max(-0.29, min(0.29, ot.pos[1]))
                    ot.vel[1] *= -0.9
                ot.vel = [v * 0.985 for v in ot.vel]
            else:
                ot.active = False
                ot.seen_ticks = 0
                ot.blind_ticks = 0
                ot.vel = [0.0, 0.0, 0.0]
                ot.last_raw_pos = None

        self._last_held_id = held_id
        self._last_track_sim_time = sim_t

    def _get_tracked_obj(self, oid: Optional[str]) -> Optional[TrackedObjectState]:
        if not oid:
            return None
        if oid in self._obj_tracks:
            return self._obj_tracks[oid]
        if oid in self.env.objects:
            obj = self.env.objects[oid]
            tr = TrackedObjectState(
                obj_id=obj.obj_id,
                name_zh=obj.name_zh,
                name_en=obj.name_en,
                aliases=list(obj.aliases),
                color_name=obj.color_name,
                hex_color=obj.hex_color,
                shape=obj.shape,
                pos=list(obj.pos),
                vel=list(obj.vel),
                radius=float(obj.radius),
                height=float(obj.height),
                mass=float(obj.mass),
                fragile=bool(obj.fragile),
                grasped=bool(obj.grasped),
                zone=obj.zone,
                visible=True,
                seen_count=1,
            )
            self._obj_tracks[oid] = tr
            return tr
        return None

    def _all_tracked_objects(self) -> Dict[str, TrackedObjectState]:
        # Ensure any newly spawned env object is mirrored, without dropping occluded tracked objects
        for oid, obj in self.env.objects.items():
            if oid not in self._obj_tracks:
                self._get_tracked_obj(oid)
        return self._obj_tracks

    def _tracked_env_view(self) -> _TrackedEnvView:
        return _TrackedEnvView(self.env, self._all_tracked_objects())

    def _get_microduck_obstacle(self) -> Optional[Dict[str, Any]]:
        """Project live tabletop Microduck bipedal robot into Franka's dynamic obstacle frame."""
        duck = self.desktop_robot
        if duck is None or not getattr(duck, "visible", True):
            return None
        # Only register as tabletop collision obstacle when workspace table is active
        if self.terrain is not None and not getattr(self.terrain.spec, "table_visible", True):
            return None
        dpos = getattr(duck, "pos", None)
        if not dpos or len(dpos) < 2:
            return None
        dyaw = float(getattr(duck, "yaw", 0.0))
        dvel = getattr(duck, "vel", [0.0, 0.0, 0.0])
        c, s = math.cos(dyaw), math.sin(dyaw)
        vx_w = float(dvel[0]) * c - float(dvel[1]) * s
        vy_w = float(dvel[0]) * s + float(dvel[1]) * c
        spd = math.hypot(vx_w, vy_w)
        # Velocity-adaptive safety radius: tight 10.6cm when idle (never blocks nearby red_mug at 13.9cm),
        # expanding smoothly to ~13.4cm when actively walking across the tabletop!
        r_safe = 0.106 + min(0.030, 0.16 * spd)
        return {
            "active": True,
            "shape": "cylinder",
            "pos": [float(dpos[0]), float(dpos[1]), 0.0],
            "vel": [vx_w, vy_w, 0.0],
            "radius": r_safe,
            "z_min": 0.0,
            "z_max": 0.266,    # Physical height 0.25m + 1.6cm overhead vault clearance
            "weight_scale": 1.35,
            "label": "Microduck Tabletop Biped",
        }

    def _build_filtered_obs(self, obs: Dict[str, Any], dt: float = 0.04) -> Dict[str, Any]:
        """Build perception-filtered observation with tracked objects, velocity obstacle, and Microduck."""
        f_obs = dict(obs)
        f_obs["objects"] = {oid: tr.to_dict() for oid, tr in self._all_tracked_objects().items()}
        f_obs["obstacle"] = self._obs_track.to_dict()

        dyn_list: List[Dict[str, Any]] = []
        if self._obs_track.active:
            dyn_list.append(
                {
                    "active": True,
                    "shape": "sphere",
                    "pos": list(self._obs_track.pos),
                    "vel": list(self._obs_track.vel),
                    "radius": self._obs_track.effective_radius(),
                    "margin": 0.092,
                    "weight_scale": 1.25,
                    "label": self._obs_track.label,
                }
            )
        duck_ob = self._get_microduck_obstacle()
        if duck_ob is not None:
            dyn_list.append(duck_ob)
        f_obs["dynamic_obstacles"] = dyn_list
        return f_obs

    def _apply_cbf_safety_filter(
        self,
        cmd: ActionCommand,
        f_obs: Dict[str, Any],
        dt: float,
    ) -> ActionCommand:
        """Real-time discrete Control Barrier Function (CBF) guardrail over fast obstacles & Microduck.

        Predicts inertia-aware next EE trajectory against extrapolated obstacles and overrides
        imminent penetrations with minimum-deviation upward-vault / radial-escape commands.
        """
        dyn_obs = f_obs.get("dynamic_obstacles") or []
        if not dyn_obs:
            return cmd

        ee = list(f_obs["robot"]["ee_pos"])
        ee_vel = list(f_obs["robot"].get("ee_vel", [0.0, 0.0, 0.0]))
        max_spd = float(getattr(self.env, "MAX_EE_SPEED", 0.52))
        max_step = max_spd * dt
        alpha_i = min(1.0, dt * 16.0)

        def _predict_ee(dx: float, dy: float, dz: float, steps: int = 1) -> List[float]:
            raw_s = math.sqrt(dx * dx + dy * dy + dz * dz) / max(dt, 1e-3)
            sc = (max_spd / raw_s) if raw_s > max_spd else 1.0
            vx_t, vy_t, vz_t = (dx * sc) / max(dt, 1e-3), (dy * sc) / max(dt, 1e-3), (dz * sc) / max(dt, 1e-3)
            p = list(ee)
            v = list(ee_vel)
            for _ in range(steps):
                v[0] += (vx_t - v[0]) * alpha_i
                v[1] += (vy_t - v[1]) * alpha_i
                v[2] += (vz_t - v[2]) * alpha_i
                p[0] = max(-0.52, min(0.52, p[0] + v[0] * dt))
                p[1] = max(-0.32, min(0.32, p[1] + v[1] * dt))
                p[2] = max(0.045, min(0.52, p[2] + v[2] * dt))
            return p

        escape = [0.0, 0.0, 0.0]
        max_urgency = 0.0
        hard_override = False

        for ob in dyn_obs:
            if not ob.get("active", True):
                continue
            opos = ob["pos"]
            ovel = ob.get("vel", [0.0, 0.0, 0.0])
            shape = ob.get("shape", "sphere")
            v_spd = math.hypot(ovel[0], ovel[1])

            horizon_steps = (1, 2, 3, 4, 5, 6) if (shape != "cylinder" and v_spd > 0.16) else (1, 2, 3)
            for k_step in horizon_steps:
                tk = k_step * dt
                op_k = [
                    max(-0.46, min(0.46, opos[0] + ovel[0] * tk)),
                    max(-0.30, min(0.30, opos[1] + ovel[1] * tk)),
                    max(0.04, min(0.46, opos[2] + ovel[2] * tk)),
                ]
                ee_k = _predict_ee(cmd.dx, cmd.dy, cmd.dz, steps=k_step)

                if shape == "cylinder":
                    # Tabletop Microduck cylindrical keep-out (physical: d_xy < 0.095 and z < 0.25)
                    r_guard = float(ob.get("radius", 0.112)) + (0.010 if (k_step > 1 and v_spd > 0.02) else 0.004)
                    z_guard = float(ob.get("z_max", 0.266)) + (0.006 if v_spd > 0.02 else 0.0)
                    rx = ee_k[0] - op_k[0]
                    ry = ee_k[1] - op_k[1]
                    d_xy = math.hypot(rx, ry)
                    if d_xy < r_guard and ee_k[2] < z_guard:
                        pen_xy = r_guard - d_xy
                        pen_z = z_guard - ee_k[2]
                        urgency = min(1.0, max(pen_xy / 0.040, (0.115 - d_xy) / 0.022) * (1.2 if k_step == 1 else 0.85))
                        max_urgency = max(max_urgency, urgency)
                        if k_step <= 2 and d_xy < 0.112:
                            hard_override = True
                        ux = rx / max(d_xy, 1e-4)
                        uy = ry / max(d_xy, 1e-4)
                        if d_xy < 1e-3:
                            ux, uy = 0.0, 1.0
                        if ee[2] >= 0.185 or pen_z <= pen_xy * 1.2:
                            escape[0] += ux * urgency * 0.65
                            escape[1] += uy * urgency * 0.65
                            escape[2] += max(1.0, urgency * 1.4)
                        else:
                            escape[0] += ux * max(1.0, urgency * 1.4)
                            escape[1] += uy * max(1.0, urgency * 1.4)
                            escape[2] += 0.85 * urgency
                else:
                    # Anisotropic velocity-aligned guard for fast horizontal obstacles:
                    # Avoids a bloated 42cm vertical sphere that traps the arm overhead while staying
                    # conservative head-on along the obstacle's XY velocity vector and swept path.
                    r_phys = float(ob.get("radius", 0.075)) + 0.04
                    rx = ee_k[0] - op_k[0]
                    ry = ee_k[1] - op_k[1]
                    rz = ee_k[2] - op_k[2]
                    d3 = math.sqrt(rx * rx + ry * ry + rz * rz)
                    if v_spd > 0.08:
                        vx_u, vy_u = ovel[0] / v_spd, ovel[1] / v_spd
                        proj_v = rx * vx_u + ry * vy_u
                        # Perpendicular XY residual
                        perp_x, perp_y = rx - proj_v * vx_u, ry - proj_v * vy_u
                        d_perp = math.hypot(perp_x, perp_y)
                        r_along = r_phys + 0.052 + min(0.068, 0.055 * v_spd)
                        r_perp = r_phys + 0.044
                        r_vert = r_phys + 0.036
                        ellip = math.sqrt(
                            (proj_v / r_along) ** 2 + (d_perp / r_perp) ** 2 + (rz / r_vert) ** 2
                        )
                        is_close = ellip < 1.0 or d3 < (r_phys + 0.034)
                        pen = max(0.0, (1.0 - ellip) * r_perp, (r_phys + 0.042) - d3)
                    else:
                        r_guard = r_phys + 0.056
                        is_close = d3 < r_guard
                        pen = max(0.0, r_guard - d3)

                    if is_close:
                        decay = 1.25 if k_step <= 2 else (0.95 if k_step <= 4 else 0.72)
                        urgency = min(1.0, (pen / 0.044) * decay)
                        max_urgency = max(max_urgency, urgency)
                        if k_step <= 3 and d3 < r_phys + 0.042:
                            hard_override = True
                        ux, uy, uz = rx / max(d3, 1e-4), ry / max(d3, 1e-4), rz / max(d3, 1e-4)
                        # Prefer clean lateral sidestep when low under a high fast obstacle,
                        # or upward vault when approaching/above the obstacle plane.
                        if rz >= -0.025 and ee[2] < 0.44:
                            uz = max(uz, 0.88 if k_step >= 3 else 0.80)
                        elif v_spd > 0.16 and ee[2] < 0.19:
                            # Sideways dodge perpendicular to fast crossing obstacle!
                            vx_u, vy_u = ovel[0] / v_spd, ovel[1] / v_spd
                            side = 1.0 if (rx * (-vy_u) + ry * vx_u) >= 0.0 else -1.0
                            ux = 0.45 * ux + 0.85 * side * (-vy_u)
                            uy = 0.45 * uy + 0.85 * side * vx_u
                            uz = max(uz, -0.35)
                        escape[0] += ux * urgency * 0.90
                        escape[1] += uy * urgency * 0.90
                        escape[2] += uz * urgency * 1.35

        if max_urgency <= 0.02:
            return cmd

        self._perception_stats["cbf_interventions"] += 1
        enorm = math.sqrt(escape[0] ** 2 + escape[1] ** 2 + escape[2] ** 2)
        if enorm < 1e-6:
            return cmd
        ex, ey, ez = (escape[0] / enorm) * max_step, (escape[1] / enorm) * max_step, (escape[2] / enorm) * max_step

        # Hard-override when penetration is imminent; proportional smooth blend otherwise
        w = 1.0 if hard_override else min(1.0, 0.50 + 0.75 * max_urgency)
        ndx = (1.0 - w) * cmd.dx + w * ex
        ndy = (1.0 - w) * cmd.dy + w * ey
        ndz = (1.0 - w) * cmd.dz + w * ez
        nmag = math.sqrt(ndx * ndx + ndy * ndy + ndz * ndz)
        if nmag > max_step:
            ndx *= max_step / nmag
            ndy *= max_step / nmag
            ndz *= max_step / nmag
        # Never open gripper while performing emergency collision evasion!
        safe_grip = min(0.0, cmd.gripper_cmd) if f_obs["robot"].get("held_object") else cmd.gripper_cmd
        return ActionCommand(
            dx=ndx,
            dy=ndy,
            dz=ndz,
            gripper_cmd=safe_grip,
            tilt=cmd.tilt,
            source="jepa_cbf_guard",
        )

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
        if self.active_task is not None or self.motion_blocked:
            return None
        t0 = time.perf_counter()
        raw_obj = self._tracked_env_view().resolve_object(partial_text)
        if raw_obj is not None:
            cur = self.env.ee_pos
            self.pre_attend_target = [
                cur[0] + (raw_obj.pos[0] - cur[0]) * 0.55,
                cur[1] + (raw_obj.pos[1] - cur[1]) * 0.55,
                max(0.24, raw_obj.pos[2] + 0.16),
            ]
            self.pre_attend_label = raw_obj.name_zh
            self.pre_attend_until = time.time() + 2.8
            obs = self._build_filtered_obs(self.observe())
            self.jepa.build_goal_latent(obs, self.pre_attend_target, self.env.gripper)
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("PRE-ATTEND", f"流式预瞄「{raw_obj.name_zh}」并预热 JEPA 目标潜变量", ms)
            return raw_obj.name_zh
        return None

    def fast_direct_nudge(self, text: str) -> Optional[str]:
        """System-1 fast directional nudge or release, guarded by JEPA Pre-Execution Safety Gate."""
        if self.motion_blocked:
            return "机械臂保护中，未执行微调。请检查硬件连接和暂停状态。"
        t0 = time.perf_counter()
        low = text.lower()

        if any(k in low for k in ["松开", "放下", "放开", "release", "drop", "open"]):
            self.invalidate_plans()
            self.nudge_target = self.pre_attend_target = None
            self.task_queue.clear()
            self.active_task = SkillTask("release_gripper", description="松开夹爪")
            return "正在松开夹爪。"

        delta, mag_tag = EmbodiedGrounder.parse_nudge_delta(text)
        dx, dy, dz = delta
        if abs(dx) + abs(dy) + abs(dz) > 1e-4:
            self.invalidate_plans()
            cur = list(self.env.ee_pos)
            candidate = [
                max(-0.48, min(0.48, cur[0] + dx)),
                max(-0.28, min(0.28, cur[1] + dy)),
                max(0.07, min(0.48, cur[2] + dz)),
            ]
            obs = self.observe()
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
        self.invalidate_plans()
        self.paused = True
        if estop:
            self.env.emergency_stop(keep_grip=True)
            self.on_arm_stop()
            self.on_control_event("stop", self.intent_revision)
        if self.active_task is not None:
            self.active_task.stable_ticks = 0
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
        if self.hardware_fault():
            return False, "硬件保护已锁定，请检查网桥并重新连接设备。"
        if not self.motion_blocked and not self.has_suspended():
            return False, "当前没有暂停的任务。"
        self.invalidate_plans()
        self.paused = False
        was_waiting = self.awaiting_arm_resume
        self.awaiting_arm_resume = False
        self.env.clear_estop()
        self.on_control_event("resume", self.intent_revision)
        if self.suspended_task is not None:
            self.active_task = self.suspended_task
            self.task_queue = deque(self.suspended_queue)
            self.suspended_task = None
            self.suspended_queue = []
            self._log_slow("RESUME", f"断点恢复执行：{self.active_task.description}")
            self.memory.record_event("skill", f"恢复任务：{self.active_task.description}", self.env.sim_time)
            return True, f"已解除安全保持，继续执行：{self.active_task.description}。"
        if was_waiting:
            return True, "已确认机械臂连接，开始同步状态。"
        return True, "已解除保持，机械臂待命。"

    # ------------------------------------------------------------------
    # Slow Loop (System 2): Unified Multi-Embodiment Skill Builder & Parser
    # ------------------------------------------------------------------

    def _repair_obj_id(self, raw: Any) -> Optional[str]:
        if not raw:
            return None
        s = str(raw).strip()
        tracked = self._all_tracked_objects()
        if s in tracked:
            return s
        obj = self.env.resolve_object(s)
        if isinstance(obj, str):
            return obj if obj in tracked else None
        if obj is not None and hasattr(obj, "obj_id"):
            return obj.obj_id
        tr = self._tracked_env_view().resolve_object(s)
        return tr.obj_id if tr is not None else None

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
        objs = self._all_tracked_objects()
        zones = self.env.zones
        args = dict(args or {})

        if name == "evict_from_zone":
            oid = self._repair_obj_id(args.get("obj_id"))
            fzid = self._repair_zone_id(args.get("from_zone_id"))
            stage_pos = args.get("stage_pos")
            if oid in objs and fzid in zones and isinstance(stage_pos, list) and len(stage_pos) >= 2:
                return SkillTask(
                    name="evict_from_zone",
                    args={
                        "obj_id": oid,
                        "from_zone_id": fzid,
                        "stage_pos": [float(stage_pos[0]), float(stage_pos[1]), 0.0],
                    },
                    description=f"满区腾挪：先将占坑物「{objs[oid].name_zh}」移出「{zones[fzid].name_zh}」",
                    embodiment="arm",
                    grounding_note=grounding_note or "crowded_zone_eviction",
                )
            return None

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
            clean_args: Dict[str, Any] = {}
            if "mount" in args:
                clean_args["mount"] = bool(args["mount"])
            if args.get("force_limit") is not None:
                clean_args["force_limit"] = float(args["force_limit"])
            if isinstance(args.get("sequence"), list) and args["sequence"]:
                clean_args["sequence"] = list(args["sequence"])
                desc = f"灵巧手执行自定义序列（{len(clean_args['sequence'])} 帧）"
            elif isinstance(args.get("targets"), list) and len(args["targets"]) >= 6:
                clean_args["targets"] = [max(0.0, min(1.0, float(v))) for v in args["targets"][:6]]
                desc = f"灵巧手自定义 6-DOF 指节姿态"
            else:
                gesture = str(args.get("gesture", "open"))
                clean_args["gesture"] = gesture
                fl_note = f" (力限{int(clean_args['force_limit'] * 100)}%)" if "force_limit" in clean_args else ""
                desc = f"灵巧手执行「{gesture}」{fl_note}"
            return SkillTask(
                name="dexhand_gesture",
                args=clean_args,
                description=desc,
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
            for extra_k in ("target_pos", "waypoints", "head", "beak", "emotion", "vel", "duration", "radius", "center", "colorway"):
                if extra_k in args and args[extra_k] is not None:
                    clean_args[extra_k] = args[extra_k]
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
            for extra_k in ("duration", "target_pos", "waypoints", "vel", "radius", "center"):
                if extra_k in args and args[extra_k] is not None:
                    clean_args[extra_k] = args[extra_k]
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
        elif name == "execute_trajectory":
            rel = bool(args.get("relative", False))
            wps = sanitize_waypoints(args.get("waypoints"), cur_ee=self.env.ee_pos, relative=rel)
            if not wps:
                return None
            reps = max(1, min(4, int(args.get("repeat", 1) or 1)))
            label = str(args.get("label", "") or f"自定义 3D 轨迹 ({len(wps)} 点)")
            return SkillTask(
                name="execute_trajectory",
                args={"waypoints": wps, "repeat": reps, "label": label, "_wp_idx": 0, "_rep_done": 0, "_hold_t": 0.0},
                description=label,
                embodiment="arm",
                grounding_note=grounding_note or "open_trajectory",
            )
        elif name == "move_to_pose":
            cur = list(self.env.ee_pos)
            target: Optional[List[float]] = None
            label = str(args.get("label", "") or "")
            raw_pos = args.get("pos")
            raw_delta = args.get("delta")
            rel_oid = self._repair_obj_id(args.get("relative_to_obj"))
            raw_off = args.get("offset")
            if rel_oid and rel_oid in objs:
                base = list(objs[rel_oid].pos)
                off = list(raw_off) if isinstance(raw_off, (list, tuple)) and len(raw_off) >= 3 else [0.0, 0.0, 0.14]
                target = [base[0] + float(off[0]), base[1] + float(off[1]), base[2] + float(off[2])]
                if not label:
                    label = f"移动至「{objs[rel_oid].name_zh}」相对位姿"
            elif isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 2:
                z_val = float(raw_pos[2]) if len(raw_pos) >= 3 else cur[2]
                target = [float(raw_pos[0]), float(raw_pos[1]), z_val]
                if not label:
                    label = f"移动末端至 ({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f})"
            elif isinstance(raw_delta, (list, tuple)) and len(raw_delta) >= 2:
                dz = float(raw_delta[2]) if len(raw_delta) >= 3 else 0.0
                target = [cur[0] + float(raw_delta[0]), cur[1] + float(raw_delta[1]), cur[2] + dz]
                if not label:
                    label = f"相对移动 (Δx={float(raw_delta[0])*100:+.0f}cm, Δy={float(raw_delta[1])*100:+.0f}cm, Δz={dz*100:+.0f}cm)"
            if target is None:
                return None
            clean = sanitize_waypoints([{
                "pos": target,
                "tilt": args.get("tilt", 0.0),
                "gripper": args.get("gripper"),
                "speed": args.get("speed", 0.90),
            }], cur_ee=cur)
            if not clean:
                return None
            wp0 = clean[0]
            return SkillTask(
                name="move_to_pose",
                args={
                    "pos": wp0["pos"],
                    "tilt": wp0["tilt"],
                    "gripper": wp0.get("gripper"),
                    "speed": wp0["speed"],
                    "label": label,
                },
                description=label,
                embodiment="arm",
                grounding_note=grounding_note or "open_pose",
            )
        elif name == "place_at_pos":
            oid = self._repair_obj_id(args.get("obj_id")) or self.env.held_object_id
            raw_pos = args.get("pos")
            if oid not in objs or not isinstance(raw_pos, (list, tuple)) or len(raw_pos) < 2:
                return None
            px = max(-0.44, min(0.44, float(raw_pos[0])))
            py = max(-0.24, min(0.24, float(raw_pos[1])))
            label = str(args.get("label", "") or f"({px:.2f}, {py:.2f})")
            return SkillTask(
                name="place_at_pos",
                args={"obj_id": oid, "pos": [round(px, 4), round(py, 4), 0.0], "label": label},
                description=f"将「{objs[oid].name_zh}」放到 {label}",
                embodiment="arm",
                grounding_note=grounding_note or "open_place",
            )
        elif name == "push_object":
            oid = self._repair_obj_id(args.get("obj_id"))
            if oid not in objs:
                return None
            obj = objs[oid]
            dist_m = max(0.04, min(0.30, float(args.get("distance_m", 0.12) or 0.12)))
            vx, vy = 1.0, 0.0
            zid = self._repair_zone_id(args.get("zone_id"))
            raw_tp = args.get("target_pos")
            raw_dir = args.get("direction", args.get("dir_xy"))
            dir_label = ""
            if zid and zid in zones:
                zc = zones[zid].center
                dx, dy = zc[0] - obj.pos[0], zc[1] - obj.pos[1]
                d = math.hypot(dx, dy)
                if d > 1e-3:
                    vx, vy = dx / d, dy / d
                    dist_m = max(0.05, min(0.38, d))
                dir_label = f"至「{zones[zid].name_zh}」"
            elif isinstance(raw_tp, (list, tuple)) and len(raw_tp) >= 2:
                dx, dy = float(raw_tp[0]) - obj.pos[0], float(raw_tp[1]) - obj.pos[1]
                d = math.hypot(dx, dy)
                if d > 1e-3:
                    vx, vy = dx / d, dy / d
                    dist_m = max(0.04, min(0.36, d))
                dir_label = f"至 ({float(raw_tp[0]):.2f}, {float(raw_tp[1]):.2f})"
            elif isinstance(raw_dir, (list, tuple)) and len(raw_dir) >= 2:
                dx, dy = float(raw_dir[0]), float(raw_dir[1])
                d = math.hypot(dx, dy)
                if d > 1e-3:
                    vx, vy = dx / d, dy / d
                    if args.get("distance_m") is None:
                        dist_m = max(0.04, min(0.30, d))
                dir_label = f"{int(round(dist_m * 100))}cm"
            else:
                ds = str(raw_dir or "right").strip().lower()
                dir_map = {
                    "right": (1.0, 0.0, "向右"),
                    "left": (-1.0, 0.0, "向左"),
                    "forward": (0.0, 1.0, "向前"),
                    "front": (0.0, 1.0, "向前"),
                    "backward": (0.0, -1.0, "向后"),
                    "back": (0.0, -1.0, "向后"),
                }
                vx, vy, d_zh = dir_map.get(ds, (1.0, 0.0, "向右"))
                dir_label = f"{d_zh} {int(round(dist_m * 100))}cm"
            return SkillTask(
                name="push_object",
                args={
                    "obj_id": oid,
                    "dir_xy": [round(vx, 4), round(vy, 4)],
                    "distance_m": round(dist_m, 4),
                    "zone_id": zid,
                    "_start_obj_pos": list(obj.pos),
                },
                description=f"推动「{obj.name_zh}」{dir_label}",
                embodiment="arm",
                grounding_note=grounding_note or "non_prehensile_push",
            )
        elif name == "save_custom_skill":
            sname = str(args.get("name", "")).strip()
            if not sname:
                return None
            return SkillTask(
                name="save_custom_skill",
                args={
                    "name": sname,
                    "description": str(args.get("description", "")),
                    "skills": args.get("skills"),
                },
                description=f"保存自定义技能「{sname}」",
                embodiment="system",
                grounding_note=grounding_note or "custom_skill_save",
            )
        return None

    def _expand_skill_spec(
        self,
        name: str,
        args: Dict[str, Any],
        grounding_note: str = "",
        concurrent: bool = False,
        _depth: int = 0,
    ) -> List[SkillTask]:
        """Expand both primitive and compound open-ended skill specs into executable SkillTasks."""
        if _depth > 2:
            return []
        objs = self._all_tracked_objects()
        args = dict(args or {})

        if name == "sort_workspace":
            canonical_sort = {
                "red_mug": "coaster_b",
                "blue_cube": "tray_a",
                "green_bottle": "recycle_c",
                "yellow_glass": "coaster_b",
                "orange_apple": "tray_a",
            }
            excl = {self._repair_obj_id(x) or str(x) for x in (args.get("exclude_obj_ids") or [])}
            out_s: List[SkillTask] = []
            for oid, dst_z in canonical_sort.items():
                if oid in excl:
                    continue
                cur_obj = objs.get(oid)
                if cur_obj is not None and cur_obj.zone != dst_z:
                    sk_s = self._make_skill("pick_and_place", {"obj_id": oid, "zone_id": dst_z}, grounding_note=grounding_note or "sort_workspace")
                    if sk_s:
                        out_s.append(sk_s)
            return out_s

        if name == "draw_shape":
            shape = str(args.get("shape", "circle")).strip().lower()
            around_oid = self._repair_obj_id(args.get("around_obj_id") or args.get("obj_id"))
            hold_oid = self._repair_obj_id(args.get("hold_obj_id"))
            center = args.get("center")
            plane = str(args.get("plane", "xz" if shape in ("heart", "star", "arc") else "xy"))
            radius = float(args.get("radius", 0.095) or 0.095)
            repeat = max(1, min(4, int(args.get("repeat", 1) or 1)))

            if around_oid and around_oid in objs and not center:
                o = objs[around_oid]
                if shape in ("tap", "poke", "press", "knock"):
                    center = [o.pos[0], o.pos[1], o.pos[2] + o.height * 0.55]
                else:
                    center = [o.pos[0], o.pos[1], max(0.24, o.pos[2] + o.height + 0.10)]
            if not center:
                center = [0.0, 0.02, 0.28 if plane == "xz" else 0.25]

            shape_zh_map = {
                "circle": "画圆", "orbit": "绕物巡视", "square": "画正方形", "triangle": "画三角形",
                "figure8": "画 8 字", "heart": "空中画爱心", "star": "画五角星", "spiral": "螺旋轨迹",
                "zigzag": "折线轨迹", "arc": "彩虹弧线", "wave": "机械臂挥手致意", "nod": "机械臂点头",
                "shake": "摇晃互动", "tap": "轻敲点按", "scan_table": "全桌面扫描",
            }
            label_base = shape_zh_map.get(shape, f"自定义轨迹({shape})")
            if hold_oid and hold_oid in objs:
                label = f"拿起「{objs[hold_oid].name_zh}」执行{label_base}"
            elif around_oid and around_oid in objs:
                label = f"围绕「{objs[around_oid].name_zh}」执行{label_base}"
            else:
                label = f"执行开放动作「{label_base}」"

            out_d: List[SkillTask] = []
            grip_override: Optional[float] = None
            if hold_oid and hold_oid in objs:
                if self.env.held_object_id != hold_oid:
                    sk_p = self._make_skill("pick_object", {"obj_id": hold_oid}, grounding_note=grounding_note or "draw_hold_pick")
                    if sk_p:
                        out_d.append(sk_p)
                grip_override = 0.0
            wps = generate_shape_waypoints(
                shape=shape,
                center=center,
                radius=radius,
                plane=plane,
                repeat=repeat,
                gripper=grip_override,
            )
            sk_t = self._make_skill(
                "execute_trajectory",
                {"label": label, "waypoints": wps, "repeat": 1},
                grounding_note=grounding_note or f"draw_shape:{shape}",
            )
            if sk_t:
                out_d.append(sk_t)
            return out_d

        if name == "swap_objects":
            oa = self._repair_obj_id(args.get("obj_a") or args.get("obj1"))
            ob = self._repair_obj_id(args.get("obj_b") or args.get("obj2"))
            if oa not in objs or ob not in objs or oa == ob:
                return []
            pos_a = [objs[oa].pos[0], objs[oa].pos[1], 0.0]
            pos_b = [objs[ob].pos[0], objs[ob].pos[1], 0.0]
            # Pick a temporary open spot clear of all objects
            tmp_spot = [0.0, -0.02, 0.0]
            best_d = -1.0
            for tx in (-0.18, 0.0, 0.16, -0.32, 0.24):
                for ty in (-0.12, 0.0, 0.14):
                    if math.hypot(tx, ty + 0.44) < 0.27:
                        continue
                    md = min(math.hypot(tx - o.pos[0], ty - o.pos[1]) - o.radius for o in objs.values())
                    if md > best_d:
                        best_d = md
                        tmp_spot = [tx, ty, 0.0]
            seq_sw = [
                self._make_skill("place_at_pos", {"obj_id": oa, "pos": tmp_spot, "label": "临时暂存点"}, grounding_note="swap_stage"),
                self._make_skill("place_at_pos", {"obj_id": ob, "pos": pos_a, "label": f"「{objs[oa].name_zh}」原位"}, grounding_note="swap_b_to_a"),
                self._make_skill("place_at_pos", {"obj_id": oa, "pos": pos_b, "label": f"「{objs[ob].name_zh}」原位"}, grounding_note="swap_a_to_b"),
            ]
            return [s for s in seq_sw if s is not None]

        if name == "arrange_line":
            raw_ids = args.get("obj_ids")
            if isinstance(raw_ids, list) and raw_ids:
                target_ids = [self._repair_obj_id(x) for x in raw_ids]
                target_ids = [x for x in target_ids if x in objs]
            else:
                target_ids = [oid for oid in objs.keys()]
            if not target_ids:
                return []
            formation = str(args.get("formation", "line")).strip().lower()
            spacing = max(0.095, min(0.16, float(args.get("spacing", 0.115) or 0.115)))
            n = len(target_ids)
            slots: List[Tuple[float, float]] = []
            if formation == "column":
                y0 = -0.5 * (n - 1) * min(0.095, spacing)
                for i in range(n):
                    slots.append((0.0, max(-0.22, min(0.22, y0 + i * min(0.095, spacing)))))
            elif formation == "circle":
                rad = 0.14
                for i in range(n):
                    th = 2.0 * math.pi * i / max(1, n)
                    slots.append((rad * math.cos(th), rad * math.sin(th)))
            else:
                x0 = -0.5 * (n - 1) * spacing
                for i in range(n):
                    slots.append((max(-0.40, min(0.40, x0 + i * spacing)), 0.02))
            form_zh = {"line": "横排队列", "column": "纵列队形", "circle": "环形阵型"}.get(formation, "整齐队形")
            out_arr: List[SkillTask] = []
            for idx_o, (oid, (sx, sy)) in enumerate(zip(target_ids, slots)):
                sk_a = self._make_skill(
                    "place_at_pos",
                    {"obj_id": oid, "pos": [round(sx, 3), round(sy, 3), 0.0], "label": f"{form_zh} #{idx_o + 1}"},
                    grounding_note=f"arrange_{formation}",
                )
                if sk_a:
                    out_arr.append(sk_a)
            return out_arr

        if name == "run_custom_skill":
            cname = str(args.get("name", "")).strip()
            entry = self.custom_skills.get(cname)
            if not entry:
                return []
            out_c: List[SkillTask] = []
            for sub in entry.get("skills", []):
                if isinstance(sub, dict) and sub.get("name"):
                    out_c.extend(
                        self._expand_skill_spec(
                            str(sub["name"]),
                            sub.get("args", {}) if isinstance(sub.get("args"), dict) else {},
                            grounding_note=f"custom_skill:{entry['name']}",
                            concurrent=concurrent,
                            _depth=_depth + 1,
                        )
                    )
            return out_c

        sk = self._make_skill(name, args, grounding_note=grounding_note, concurrent=concurrent)
        return [sk] if sk is not None else []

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
        masked = re.sub(r"(?:别|不要|不用|不必|千万别|千万不要|不)\s*(?:停下|停止|暂停|停)", " ", clause_low)
        masked = re.sub(r"\b(?:don'?t|do\s+not|never|without|not)\s+(?:stop|halt)\b", " ", masked)
        if any(k in masked for k in ["停", "stop", "halt", "立正"]):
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
        coords = parse_xyz_coords(clause_low)
        if coords is not None:
            return {"action": "walk_to", "target_pos": [coords[0], coords[1]]}
        if any(k in clause_low for k in ["正方形", "方形", "square"]):
            return {"action": "square"}
        if any(k in clause_low for k in ["三角形", "三角", "triangle"]):
            return {"action": "triangle"}
        if any(k in clause_low for k in ["8字", "八字", "figure8", "figure 8"]):
            return {"action": "figure8"}
        if any(k in clause_low for k in ["转一圈", "转圈", "spin"]):
            return {"action": "spin"}
        if any(k in clause_low for k in ["圆圈", "画圆", "绕圈", "circle"]):
            return {"action": "circle"}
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
        masked_stop = re.sub(r"(?:别|不要|不用|不必|千万别|千万不要|不)\s*(?:停下|停止|暂停|停)", " ", low)
        masked_stop = re.sub(r"\b(?:don'?t|do\s+not|never|without|not)\s+(?:stop|halt)\b", " ", masked_stop)
        if any(k in masked_stop for k in ["停", "stop", "halt", "立正"]):
            return {"action": "stop"}
        if any(k in low for k in ["看看", "看", "盯", "注视", "look at", "watch", "track"]):
            oids, _ = EmbodiedGrounder.resolve_objects(clause, self._tracked_env_view(), self.memory, self.models, excluded)
            if oids:
                return {"action": "look_at", "target": oids[0]}
            return {"action": "look_at", "target": "arm_ee"}
        coords = parse_xyz_coords(clause)
        if coords is not None:
            return {"action": "walk_to", "target_pos": [coords[0], coords[1]]}
        if any(k in low for k in ["旁边", "附近", "面前", "到", "走近", "walk to"]) and any(k in low for k in ["走", "去", "过来", "walk", "go"]):
            oids, _ = EmbodiedGrounder.resolve_objects(clause, self._tracked_env_view(), self.memory, self.models, excluded)
            if oids:
                return {"action": "walk_to_object", "target": oids[0]}
        if any(k in low for k in ["正方形", "方形", "square"]):
            return {"action": "square"}
        if any(k in low for k in ["三角形", "三角", "triangle"]):
            return {"action": "triangle"}
        if any(k in low for k in ["圆圈", "画圆", "绕一圈", "绕桌", "circle"]):
            return {"action": "circle"}
        if any(k in low for k in ["转圈", "转一圈", "spin"]):
            return {"action": "spin"}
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
        elif any(k in clause_low for k in ["点赞", "竖大拇指", "大拇指", "thumbs up", "thumb up"]):
            args["gesture"] = "thumbs_up"
        elif any(k in clause_low for k in ["摇滚", "rock"]):
            args["gesture"] = "rock"
        elif any(k in clause_low for k in ["比6", "比个6", "shaka", "call six"]):
            args["gesture"] = "call_six"
        elif any(k in clause_low for k in ["比心", "finger heart", "heart pinch"]):
            args["gesture"] = "heart_pinch"
        elif any(k in clause_low for k in ["弹钢琴", "波浪指", "钢琴", "piano"]):
            args["gesture"] = "piano_wave"
        elif any(k in clause_low for k in ["数字1", "比1", "比个1", "count 1"]):
            args["gesture"] = "count_1"
        elif any(k in clause_low for k in ["数字2", "比2", "比个2", "count 2"]):
            args["gesture"] = "count_2"
        elif any(k in clause_low for k in ["数字3", "比3", "比个3", "count 3"]):
            args["gesture"] = "count_3"
        elif any(k in clause_low for k in ["数字4", "比4", "比个4", "count 4"]):
            args["gesture"] = "count_4"
        elif any(k in clause_low for k in ["数字5", "比5", "比个5", "count 5"]):
            args["gesture"] = "count_5"
        else:
            m_arr = re.search(r"\[([0-9.,\s]+)\]", clause_low)
            if m_arr:
                vals = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m_arr.group(1))]
                if len(vals) >= 6:
                    args["targets"] = [max(0.0, min(1.0, v)) for v in vals[:6]]
                else:
                    args["gesture"] = "open"
            else:
                args["gesture"] = "open"
        if any(k in clause_low for k in ["轻", "易碎", "玻璃", "gentle", "fragile"]):
            args["force_limit"] = min(float(args.get("force_limit", 0.35)), 0.35)
        return args

    def _parse_local_skills(self, text: str) -> List[SkillTask]:
        """Unified multi-embodiment Chinese/English compound task parser with semantic grounding."""
        tracked_env = self._tracked_env_view()
        cleaned_text, excluded_objs = EmbodiedGrounder.extract_exclusions(text, tracked_env)
        low = cleaned_text.lower().strip()
        grounding_methods: List[str] = []

        # Quick check: save last executed motion as a reusable custom skill ("把刚才的动作保存为 迎宾舞")
        save_name = parse_save_skill_name(text)
        if save_name:
            sk_sv = self._make_skill("save_custom_skill", {"name": save_name}, grounding_note="nl_save_custom_skill")
            return [sk_sv] if sk_sv else []

        # Quick check: replay a user-saved custom skill by name
        matched_custom = self.custom_skills.match_utterance(text)
        if matched_custom is not None:
            expanded = self._expand_skill_spec("run_custom_skill", {"name": matched_custom["name"]}, grounding_note=f"custom_skill:{matched_custom['name']}")
            if expanded:
                self.last_grounding = {
                    "utterance": text,
                    "method": f"custom_skill:{matched_custom['name']}",
                    "exclusions": [],
                    "embodiments": list(dict.fromkeys(s.embodiment for s in expanded)),
                }
                return expanded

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

            # 5) Arm Manipulation Skills (using EmbodiedGrounder on tracked objects!)
            obj_ids, obj_reason = EmbodiedGrounder.resolve_objects(clause, tracked_env, self.memory, self.models, excluded_objs)
            zone_id, zone_reason = EmbodiedGrounder.resolve_zone(clause, tracked_env, self.memory)
            g_note = f"{obj_reason}|{zone_reason}"

            # 5A) Open-Ended Swap Two Objects ("交换红杯和蓝块的位置")
            if any(k in cl for k in ["交换", "互换", "对调", "swap"]) and len(obj_ids) >= 2:
                sw_skills = self._expand_skill_spec("swap_objects", {"obj_a": obj_ids[0], "obj_b": obj_ids[1]}, grounding_note=g_note)
                if sw_skills:
                    skills.extend(sw_skills)
                    embodiments_used.append("arm")
                    grounding_methods.append(f"swap:{obj_ids[0]}<->{obj_ids[1]}")
                continue

            # 5B) Open-Ended Multi-Object Formation Choreography ("排成一排", "摆成一列", "围成一个圈")
            if any(k in cl for k in ["排成一排", "摆成一排", "排成一行", "排成一列", "摆成一列", "围成一圈", "围成一个圈", "整齐排列", "line up", "arrange"]):
                formation = "column" if any(k in cl for k in ["一列", "纵列", "column"]) else ("circle" if any(k in cl for k in ["一圈", "圆圈", "circle"]) else "line")
                arr_ids = obj_ids if len(obj_ids) >= 2 else [oid for oid in tracked_env.objects.keys() if oid not in set(excluded_objs)]
                arr_skills = self._expand_skill_spec("arrange_line", {"obj_ids": arr_ids, "formation": formation}, grounding_note=f"arrange:{formation}")
                if arr_skills:
                    skills.extend(arr_skills)
                    embodiments_used.append("arm")
                    grounding_methods.append(f"arrange:{formation}")
                continue

            # 5C) Non-Prehensile Push / Slide ("把蓝块往右推12厘米", "把苹果推到A区托盘")
            if any(k in cl for k in ["推", "滑到", "滑向", "拨到", "push", "slide"]) and obj_ids:
                dist_m = parse_distance_m(clause, default_m=0.12)
                push_args: Dict[str, Any] = {"obj_id": obj_ids[0], "distance_m": dist_m}
                coords_p = parse_xyz_coords(clause)
                if zone_id is not None:
                    push_args["zone_id"] = zone_id
                elif coords_p is not None:
                    push_args["target_pos"] = [coords_p[0], coords_p[1]]
                else:
                    dvec = parse_direction_vector(clause, dist_m=dist_m)
                    if dvec is not None and (abs(dvec[0]) > 1e-4 or abs(dvec[1]) > 1e-4):
                        push_args["direction"] = [dvec[0], dvec[1]]
                    else:
                        push_args["direction"] = "right"
                sk_push = self._make_skill("push_object", push_args, grounding_note=f"push|{g_note}")
                if sk_push:
                    skills.append(sk_push)
                    embodiments_used.append("arm")
                    grounding_methods.append(f"push:{obj_ids[0]}")
                continue

            # 5D) Tap / Knock / Poke ("轻轻敲两下蓝块", "点按红杯")
            if any(k in cl for k in ["敲", "点按", "碰一下", "戳一下", "tap", "knock", "poke"]) and obj_ids:
                reps = parse_repeat_count(clause, default_n=2)
                tap_skills = self._expand_skill_spec("draw_shape", {"shape": "tap", "around_obj_id": obj_ids[0], "repeat": reps}, grounding_note=f"tap|{g_note}")
                if tap_skills:
                    skills.extend(tap_skills)
                    embodiments_used.append("arm")
                    grounding_methods.append(f"tap:{obj_ids[0]}x{reps}")
                continue

            # 5E) Shake / Wave / Nod / Orbit / Draw Geometric Shapes ("画圆", "画爱心", "画五角星", "摇一摇红杯", "挥手")
            shape_hit = detect_shape_keyword(clause)
            if shape_hit is not None and zone_id is None:
                reps = parse_repeat_count(clause, default_n=1)
                sh_args: Dict[str, Any] = {"shape": shape_hit, "repeat": reps}
                if shape_hit in ("shake",) and obj_ids:
                    sh_args["hold_obj_id"] = obj_ids[0]
                elif obj_ids and any(k in cl for k in ["绕", "围绕", "上方", "around", "above", "orbit"]):
                    sh_args["around_obj_id"] = obj_ids[0]
                elif obj_ids and any(k in cl for k in ["拿着", "抓着", "拿起", "holding", "with"]):
                    sh_args["hold_obj_id"] = obj_ids[0]
                coords_sh = parse_xyz_coords(clause)
                if coords_sh is not None:
                    sh_args["center"] = [coords_sh[0], coords_sh[1], coords_sh[2] if len(coords_sh) >= 3 else 0.26]
                if any(k in cl for k in ["竖直", "立面", "空中", "前面", "vertical", "in the air"]) and shape_hit in ("circle", "square", "triangle", "heart", "star", "figure8"):
                    sh_args["plane"] = "xz"
                sh_skills = self._expand_skill_spec("draw_shape", sh_args, grounding_note=f"shape:{shape_hit}")
                if sh_skills:
                    skills.extend(sh_skills)
                    embodiments_used.append("arm")
                    grounding_methods.append(f"shape:{shape_hit}")
                continue

            # 5F) Open-Space / Relative-Coordinate Placement ("把红杯放到桌子中间", "把绿瓶放到蓝块左边10厘米", "把苹果放到红杯和蓝块中间", "把红杯放到 (0.1, -0.05)")
            if zone_id is None and any(k in cl for k in ["放到", "放在", "摆到", "放至", "移到", "place", "put"]):
                place_oid = obj_ids[0] if obj_ids else self.env.held_object_id
                target_xy: Optional[List[float]] = None
                place_label = ""
                coords_pl = parse_xyz_coords(clause)
                if coords_pl is not None:
                    target_xy = [coords_pl[0], coords_pl[1]]
                    place_label = f"坐标 ({coords_pl[0]:.2f}, {coords_pl[1]:.2f})"
                elif any(k in cl for k in ["桌子中间", "桌子正中", "桌面中间", "桌面中央", "正中央", "正中间", "table center", "center of table"]):
                    target_xy = [0.0, 0.02]
                    place_label = "桌面正中央"
                elif len(obj_ids) >= 3 and any(k in cl for k in ["中间", "之间", "between"]):
                    oa, ob = tracked_env.objects[obj_ids[1]], tracked_env.objects[obj_ids[2]]
                    target_xy = [(oa.pos[0] + ob.pos[0]) * 0.5, (oa.pos[1] + ob.pos[1]) * 0.5]
                    place_label = f"「{oa.name_zh}」与「{ob.name_zh}」中间"
                elif len(obj_ids) >= 2:
                    ref_o = tracked_env.objects[obj_ids[1]]
                    dist_m = parse_distance_m(clause, default_m=0.11)
                    dvec = parse_direction_vector(clause, dist_m=dist_m)
                    if dvec is not None and (abs(dvec[0]) > 1e-4 or abs(dvec[1]) > 1e-4):
                        target_xy = [ref_o.pos[0] + dvec[0], ref_o.pos[1] + dvec[1]]
                        place_label = f"「{ref_o.name_zh}」偏移 ({dvec[0]*100:+.0f}cm, {dvec[1]*100:+.0f}cm)"
                    elif any(k in cl for k in ["旁边", "附近", "next to", "beside"]):
                        target_xy = [ref_o.pos[0] + 0.11, ref_o.pos[1]]
                        place_label = f"「{ref_o.name_zh}」旁边"
                if place_oid and target_xy is not None:
                    sk_pl = self._make_skill("place_at_pos", {"obj_id": place_oid, "pos": target_xy, "label": place_label}, grounding_note=f"open_place|{g_note}")
                    if sk_pl:
                        skills.append(sk_pl)
                        embodiments_used.append("arm")
                        grounding_methods.append(f"place_at_pos:{place_oid}")
                    continue

            # 5G) Arbitrary 3D Pose / Relative Offset Move ("移动到 (0.15, 0.1, 0.25)", "向右移动12厘米", "移到红杯上方10厘米")
            if zone_id is None and any(k in cl for k in ["移动", "移到", "抬高", "降低", "坐标", "move to", "go to", "shift", "lift", "lower", "向右", "向左", "向前", "向后", "向上", "向下"]):
                coords_mv = parse_xyz_coords(clause)
                dist_m = parse_distance_m(clause, default_m=0.10)
                dvec = parse_direction_vector(clause, dist_m=dist_m)
                mv_args: Optional[Dict[str, Any]] = None
                if coords_mv is not None:
                    mv_args = {"pos": [coords_mv[0], coords_mv[1], coords_mv[2] if len(coords_mv) >= 3 else self.env.ee_pos[2]]}
                elif any(k in cl for k in ["桌子中间", "桌面中央", "正中央", "table center"]):
                    mv_args = {"pos": [0.0, 0.02, 0.26], "label": "移至桌面正中央上方"}
                elif obj_ids and dvec is not None:
                    mv_args = {"relative_to_obj": obj_ids[0], "offset": [dvec[0], dvec[1], max(0.10, dvec[2] if dvec[2] > 0 else 0.14)]}
                elif dvec is not None:
                    mv_args = {"delta": dvec}
                if mv_args is not None:
                    sk_mv = self._make_skill("move_to_pose", mv_args, grounding_note="open_pose")
                    if sk_mv:
                        skills.append(sk_mv)
                        embodiments_used.append("arm")
                        grounding_methods.append("move_to_pose")
                    continue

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
        return self.skills.dispatch(self, sk)

    def _hydrate_arm_task_priors(self, task: SkillTask) -> None:
        """Apply fragile guards, active memory lessons, and discourse focus onto an arm SkillTask."""
        oid = task.args.get("obj_id") or task.args.get("src_obj_id")
        zid = task.args.get("zone_id")

        obj = self._get_tracked_obj(oid)
        if oid and obj is not None:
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
        if held and first.embodiment == "arm" and first.name in ("pick_and_place", "pick_object", "stack_object", "pour_into", "evict_from_zone", "place_at_pos", "push_object"):
            target_oid = first.args.get("obj_id") or first.args.get("src_obj_id")
            held_obj = self._get_tracked_obj(held)
            if target_oid and held != target_oid and held_obj is not None:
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
        if self.motion_blocked:
            return {"ok": False, "skills": [], "reply": "机械臂保护中，请检查硬件连接和暂停状态。"}
        revision = self.invalidate_plans()
        raw_obs = self.observe()
        self._update_perception_tracks(raw_obs, dt=0.04)
        obs = self._build_filtered_obs(raw_obs, dt=0.04)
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
            "vision_detections": (
                list(getattr(self.models, "latest_detections", {}).get("exo", []))[:6]
                if self.models is not None
                else []
            ),
        }

        live_images: List[Tuple[str, bytes]] = []
        if self.cameras is not None and self.llm.is_remote_enabled():
            for cam_id in ("exo", "wrist"):
                raw_img = self.cameras.get_latest_jpeg(cam_id)
                if raw_img:
                    live_images.append((cam_id, raw_img))

        skills: List[SkillTask] = []
        reply = ""
        planner_src = "local_htn_v2"

        remote_res = await self.llm.plan_with_remote(
            user_text,
            obs,
            extra_ctx=extra_ctx,
            images=live_images or None,
        )
        # No await between this commit check and dispatch, including side devices.
        if revision != self.intent_revision or self.motion_blocked:
            return {"ok": False, "stale": True, "skills": [], "reply": "计划已失效。"}
        if remote_res and isinstance(remote_res, dict):
            rem_intent = str(remote_res.get("intent", "TASK") or "TASK").upper()
            reply = str(remote_res.get("reply", "") or "")
            planner_src = f"remote_llm:{self.llm.last_model_used or self.llm.cfg.model}"
            raw_skills = remote_res.get("skills") if isinstance(remote_res.get("skills"), list) else []

            if rem_intent == "HARD_STOP":
                self.suspend_active(f"远端VLM安全急停：{user_text}", estop=True)
                return {
                    "ok": True,
                    "intent_override": "HARD_STOP",
                    "planner": planner_src,
                    "reply": reply or "已安全急停并保持当前姿态。",
                    "skills": [],
                }
            if rem_intent == "RESUME":
                # Only the explicit operator intent handler can resume.
                ok_res, res_msg = False, "请明确说「继续」以恢复。"
                return {
                    "ok": ok_res,
                    "intent_override": "RESUME",
                    "planner": planner_src,
                    "reply": res_msg,
                    "skills": [],
                }
            if rem_intent == "READ_ONLY_QA":
                self._log_slow("VLM-QA", f"远端多模态只读回复（{planner_src}）：{reply[:60]}")
                return {
                    "ok": True,
                    "intent_override": "READ_ONLY_QA",
                    "planner": planner_src,
                    "reply": reply or "当前工作台处于安全待命状态，未执行额外动作。",
                    "skills": [],
                }

            for item in raw_skills:
                if not isinstance(item, dict):
                    continue
                sname = str(item.get("name", ""))
                sargs = item.get("args", {}) if isinstance(item.get("args"), dict) else {}
                expanded = self._expand_skill_spec(sname, sargs, grounding_note="remote_vlm")
                skills.extend(expanded)

        if not skills:
            skills = self._parse_local_skills(user_text)

        if not skills:
            self._log_slow("PARSE-MISS", f"未解析到明确操作原语：{user_text}")
            return {
                "ok": False,
                "planner": planner_src,
                "reply": "我没完全听清指令。除标准抓取整理外，你也可以尝试任意开放动作：'在空中画个爱心'、'把蓝块往右推12厘米'、'把红杯放到桌面正中央'、'交换红杯和蓝块'、'让宇树狗走正方形' 或 '把刚才的动作保存为 迎宾舞'。",
                "skills": [],
            }

        self.pre_attend_target = self.nudge_target = None
        # Remember executable program so users can immediately teach/save it as a named custom skill!
        if skills and not all(s.name == "save_custom_skill" for s in skills):
            self.last_executed_program = [
                {"name": s.name, "args": {k: v for k, v in s.args.items() if not str(k).startswith("_")}}
                for s in skills
                if s.name not in ("save_custom_skill", "safe_setdown")
            ]

        # Partition skills: execute synchronous barrier env switches & concurrent non-arm embodiment tasks immediately!
        arm_skills: List[SkillTask] = []
        dispatched_notes: List[str] = []
        all_planned_dicts = [s.to_dict() for s in skills]

        for sk in skills:
            if sk.embodiment != "arm":
                ok_side, note_side = self._execute_non_arm_skill(sk)
                if not ok_side:
                    return {"ok": False, "reply": note_side, "skills": all_planned_dicts,
                            "completed_side_actions": dispatched_notes}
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

    def execute_skill_program(
        self,
        skill_specs: List[Dict[str, Any]],
        label: str = "自定义动作程序",
        is_redirect: bool = False,
    ) -> Dict[str, Any]:
        """Directly compile & dispatch an arbitrary structured list of skill specs (REST / UI / Custom Skills)."""
        if self.motion_blocked:
            return {"ok": False, "skills": [], "reply": "机械臂保护中，请检查硬件连接和暂停状态。"}
        raw_obs = self.observe()
        self._update_perception_tracks(raw_obs, dt=0.04)

        skills: List[SkillTask] = []
        for item in (skill_specs or []):
            if not isinstance(item, dict) or not item.get("name"):
                continue
            sname = str(item["name"])
            sargs = item.get("args", {}) if isinstance(item.get("args"), dict) else {}
            skills.extend(self._expand_skill_spec(sname, sargs, grounding_note=f"program:{label}"))

        if not skills:
            return {"ok": False, "skills": [], "reply": "未解析到有效动作步骤，请检查 JSON 参数。"}

        self.invalidate_plans()
        self.pre_attend_target = self.nudge_target = None
        if not all(s.name == "save_custom_skill" for s in skills):
            self.last_executed_program = [
                {"name": s.name, "args": {k: v for k, v in s.args.items() if not str(k).startswith("_")}}
                for s in skills
                if s.name not in ("save_custom_skill", "safe_setdown")
            ]

        arm_skills: List[SkillTask] = []
        dispatched_notes: List[str] = []
        all_planned_dicts = [s.to_dict() for s in skills]
        for sk in skills:
            if sk.embodiment != "arm":
                ok_side, note_side = self._execute_non_arm_skill(sk)
                if not ok_side:
                    return {"ok": False, "reply": note_side, "skills": all_planned_dicts,
                            "completed_side_actions": dispatched_notes}
                dispatched_notes.append(note_side)
            else:
                arm_skills.append(sk)

        if arm_skills:
            arm_skills = self._inject_precondition_setdown(arm_skills)
            for sk in arm_skills:
                self._hydrate_arm_task_priors(sk)
            if is_redirect:
                self.active_task = None
                self.task_queue.clear()
            for sk in arm_skills:
                self.task_queue.append(sk)
            if self.active_task is None and self.task_queue:
                self.active_task = self.task_queue.popleft()
                self.active_task.last_progress_ee = list(self.env.ee_pos)
                self.memory.record_event("skill", f"开始：{self.active_task.description}", self.env.sim_time)

        summary = dispatched_notes + [s.description for s in arm_skills[:3]]
        reply = f"已启动「{label}」：" + " → ".join(summary[:4]) + "。"
        self._log_slow("OPEN-MOTION", reply)
        return {"ok": True, "reply": reply, "skills": all_planned_dicts}

    # ------------------------------------------------------------------
    # Real-time 25Hz Control Tick: Crowded-Zone Eviction + Verify-Reflect-Recover + JEPA Safety Gate
    # ------------------------------------------------------------------

    def _find_free_place_slot(
        self,
        zone_id: str,
        obj_id: str,
        margin_extra: float = 0.015,
        ignore_oids: Optional[set] = None,
    ) -> Tuple[List[float], bool, float]:
        """Search dense safe interior grid of `zone_id` for a non-overlapping placement coordinate.

        Returns `(best_slot_3d, is_collision_free, best_clearance_gap_m)`.
        """
        z = self.env.zones[zone_id]
        cx, cy, _ = z.center
        sx, sy = float(z.size[0]), float(z.size[1])
        # Two-pass inward margin: first keep >= 2.8cm inside boundary so 3.5cm camera bias
        # still lands cleanly inside the zone; widen to >= 1.4cm only if the core is crowded.
        tracked = self._all_tracked_objects()
        tgt_obj = tracked.get(obj_id)
        tgt_r = float(tgt_obj.radius) if tgt_obj is not None else 0.036
        ignore = set(ignore_oids or ())
        ignore.add(obj_id)

        others = [
            o for oid, o in tracked.items()
            if oid not in ignore and not o.grasped
        ]

        def _search_grid(hx_lim: float, hy_lim: float) -> Tuple[Optional[Tuple[float, float, float, float]], Tuple[float, float, float, float]]:
            xs = [0.0] + [(-hx_lim + 2.0 * hx_lim * i / 6.0) for i in range(7)]
            ys = [0.0] + [(-hy_lim + 2.0 * hy_lim * j / 6.0) for j in range(7)]
            candidates: List[Tuple[float, float]] = [(0.0, 0.0)]
            seen_pts = {(0.0, 0.0)}
            for ox in xs:
                for oy in ys:
                    key = (round(ox, 4), round(oy, 4))
                    if key not in seen_pts:
                        seen_pts.add(key)
                        candidates.append((ox, oy))
            b_free: Optional[Tuple[float, float, float, float]] = None
            b_any: Tuple[float, float, float, float] = (-1e9, 0.0, cx, cy)
            for ox, oy in candidates:
                px, py = cx + ox, cy + oy
                if not z.contains([px, py, 0.0]):
                    continue
                if not others:
                    min_gap = 0.25
                else:
                    min_gap = min(
                        math.hypot(other.pos[0] - px, other.pos[1] - py) - (tgt_r + float(other.radius))
                        for other in others
                    )
                dist_c = math.hypot(ox, oy)
                if min_gap >= margin_extra:
                    eff_score = min(min_gap, 0.055) - 0.18 * dist_c
                    if b_free is None or eff_score > b_free[0]:
                        b_free = (eff_score, min_gap, px, py)
                if min_gap > b_any[0] or (abs(min_gap - b_any[0]) < 1e-4 and -dist_c > b_any[1]):
                    b_any = (min_gap, -dist_c, px, py)
            return b_free, b_any

        hx_core = max(0.025, min(sx * 0.36, sx * 0.55 - 0.028))
        hy_core = max(0.025, min(sy * 0.36, sy * 0.55 - 0.028))
        best_free, best_any = _search_grid(hx_core, hy_core)
        if best_free is None:
            hx_wide = max(0.03, min(sx * 0.48, sx * 0.55 - 0.014))
            hy_wide = max(0.03, min(sy * 0.48, sy * 0.55 - 0.014))
            best_free, best_any = _search_grid(hx_wide, hy_wide)

        if best_free is not None:
            return [best_free[2], best_free[3], 0.0], True, best_free[1]
        return [best_any[2], best_any[3], 0.0], False, best_any[0]

    def _choose_eviction_occupant(self, zone_id: str, target_obj_id: str) -> Optional[str]:
        """Select the blocking occupant inside `zone_id` whose eviction maximizes resulting free clearance."""
        z = self.env.zones[zone_id]
        cx, cy, _ = z.center
        tracked = self._all_tracked_objects()
        blockers: List[TrackedObjectState] = []
        for oid, o in tracked.items():
            if oid == target_obj_id or o.grasped:
                continue
            if o.zone == zone_id or (
                abs(o.pos[0] - cx) <= z.size[0] * 0.72 and abs(o.pos[1] - cy) <= z.size[1] * 0.72
            ):
                blockers.append(o)
        if not blockers:
            return None

        best_oid: Optional[str] = None
        best_score = -1e9
        for cand in blockers:
            _, is_free_after, gap_after = self._find_free_place_slot(
                zone_id, target_obj_id, margin_extra=0.015, ignore_oids={cand.obj_id}
            )
            # Maximize resulting slot clearance; strongly prefer non-fragile blockers (faster eviction!) and center blockers
            frag_pen = -0.055 if cand.fragile else 0.0
            center_bonus = -0.05 * math.hypot(cand.pos[0] - cx, cand.pos[1] - cy)
            score = (0.12 if is_free_after else 0.0) + gap_after + frag_pen + center_bonus
            if score > best_score:
                best_score = score
                best_oid = cand.obj_id
        return best_oid

    def _find_free_table_spot(
        self,
        evict_oid: str,
        avoid_zone_id: str,
        near_pos: List[float],
    ) -> List[float]:
        """Find the nearest unobstructed open-table staging point outside `avoid_zone_id` (and other zones)."""
        tracked = self._all_tracked_objects()
        ev_obj = tracked.get(evict_oid)
        ev_r = float(ev_obj.radius) if ev_obj is not None else 0.036
        others = [o for oid, o in tracked.items() if oid != evict_oid and not o.grasped]
        duck = self._get_microduck_obstacle()
        avoid_z = self.env.zones[avoid_zone_id]

        best_outside_all: Optional[Tuple[float, float, float]] = None
        best_outside_target: Optional[Tuple[float, float, float]] = None

        xs = [-0.36 + 0.06 * i for i in range(13)]
        ys = [-0.20 + 0.05 * j for j in range(9)]
        for x in xs:
            for y in ys:
                # Keep safe clearance from Franka base
                if math.hypot(x, y + 0.44) < 0.27:
                    continue
                # Must stay clearly outside the crowded source zone (+4.5cm buffer)
                if (
                    abs(x - avoid_z.center[0]) <= avoid_z.size[0] * 0.55 + 0.045
                    and abs(y - avoid_z.center[1]) <= avoid_z.size[1] * 0.55 + 0.045
                ):
                    continue
                # Must not collide with any other tabletop object (+3.2cm margin)
                if any(math.hypot(x - o.pos[0], y - o.pos[1]) < (ev_r + float(o.radius) + 0.032) for o in others):
                    continue
                # Soft penalty if close to Microduck
                duck_pen = 0.0
                if duck is not None and math.hypot(x - duck["pos"][0], y - duck["pos"][1]) < 0.14:
                    duck_pen = 0.18
                dist_near = math.hypot(x - near_pos[0], y - near_pos[1]) + duck_pen
                in_any_zone = any(z.contains([x, y, 0.0]) for z in self.env.zones.values())
                if not in_any_zone:
                    if best_outside_all is None or dist_near < best_outside_all[0]:
                        best_outside_all = (dist_near, x, y)
                if best_outside_target is None or dist_near < best_outside_target[0]:
                    best_outside_target = (dist_near, x, y)

        if best_outside_all is not None:
            return [best_outside_all[1], best_outside_all[2], 0.0]
        if best_outside_target is not None:
            return [best_outside_target[1], best_outside_target[2], 0.0]
        return [0.0, 0.02, 0.0]

    def _place_slot(self, zone_id: str, obj_id: str) -> List[float]:
        """Compute highest-clearance 3D drop coordinate inside a target zone."""
        slot, _, _ = self._find_free_place_slot(zone_id, obj_id, margin_extra=0.020)
        return slot

    def _recover_verification(self, task, sample, detail):
        return self.skills.recover(self, task, sample, detail)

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
        obj_tr = self._get_tracked_obj(oid)
        obj_label = obj_tr.name_zh if obj_tr is not None else str(oid or "目标物体")

        if slip or (task.phase in ("lift", "transit", "descend_place", "pour_move", "pour_tilt") and oid and held != oid):
            if task.name not in ("pick_object", "pick_and_place", "stack_object", "pour_into",
                                 "place_at_pos", "evict_from_zone", "place_held"):
                return
            if task.retries >= task.max_retries:
                task.failure_reason = "REGRASP_LIMIT"
                return
            task.verify_ticks = task.stable_ticks = 0
            self.on_recovery(task, "REGRASP_AFTER_SLIP", task.retries + 1)
            task.phase = "approach_above"
            task.phase_timer = 0.0
            task.retries += 1
            if obj_tr is not None:
                task.args["_grasp_anchor_pos"] = list(obj_tr.pos)
            is_frag = bool(obj_tr.fragile) if obj_tr is not None else True
            task.gentle_mode = True
            task.speed_scale = min(task.speed_scale, 0.68 if is_frag else 0.88)
            task.carry_z_bonus = max(task.carry_z_bonus, 0.03)
            self.verification_stats["recoveries"] += 1
            if oid:
                self._slip_grace_ticks[oid] = max(self._slip_grace_ticks.get(oid, 0), 8)
                self.memory.learn_lesson(
                    scope=f"obj:{oid}",
                    rule="gentle_grasp",
                    reason=f"执行中发生滑脱，自动启用低速柔顺抓取 ({'0.68×' if is_frag else '0.88×'}) 与高弧避障",
                    sim_time=self.env.sim_time,
                    speed_scale=0.68 if is_frag else 0.88,
                    force_limit=0.35 if is_frag else 0.55,
                    carry_z_bonus=0.03,
                )
            msg = f"检测到物体滑落/偏移（E_t={surprise:.2f}），JEPA 反思触发柔顺重抓并固化经验！"
            self._log_slow("REFLECT-REGRASP", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice("检测到物体移位，JEPA 重规划重新柔顺抓取。", "JEPA-REFLEX")
        elif task.phase in ("approach_above", "descend_grasp", "close_grip") and oid and held != oid and obj_tr is not None:
            # Noise-gated retrack: only reset phase if Kalman-filtered pose actually shifted > 4.5cm!
            anchor = task.args.get("_grasp_anchor_pos")
            shifted = True
            if isinstance(anchor, list) and len(anchor) >= 2:
                shifted = math.hypot(obj_tr.pos[0] - anchor[0], obj_tr.pos[1] - anchor[1]) > 0.045
            if shifted and not obj_tr.outlier_streak:
                if task.retries >= task.max_retries:
                    task.failure_reason = "REGRASP_LIMIT"
                    return
                self.on_recovery(task, "GRASP_RELOCALIZED", task.retries + 1)
                task.args["_grasp_anchor_pos"] = list(obj_tr.pos)
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.retries += 1
                msg = f"JEPA 惊奇度 E_t={surprise:.2f} 触发实时重追踪「{obj_label}」新坐标"
                self._log_slow("REFLECT-RETRACK", msg)
                self.memory.record_event("reflection", msg, self.env.sim_time)
                self.emit_voice(f"发现{obj_label}移动了，正在重新追踪。", "JEPA-REFLEX")
        elif obs_active:
            task.carry_z_bonus = max(task.carry_z_bonus, 0.04)
            msg = f"JEPA 惊奇度 E_t={surprise:.2f} 检测到新障碍物，CEM 潜在空间 MPC 自动抬高绕障"
            self._log_slow("REFLECT-AVOID", msg)
            self.memory.record_event("reflection", msg, self.env.sim_time)
            self.emit_voice("检测到路径障碍物，JEPA 正在规划绕行轨迹。", "JEPA-REFLEX")

    def _is_point_blocked_by_obstacle(self, pt: List[float], obs: Dict[str, Any], margin: float = 0.055) -> bool:
        """Check whether a 3D grasp/place target is blocked by ANY active sphere obstacle or tabletop Microduck."""
        dyn_obs = obs.get("dynamic_obstacles")
        if isinstance(dyn_obs, list) and dyn_obs:
            for ob in dyn_obs:
                if not ob.get("active", True):
                    continue
                opos = ob["pos"]
                ovel = ob.get("vel", [0.0, 0.0, 0.0])
                shape = ob.get("shape", "sphere")
                # Check current + short predicted future position (avoid premature freeze when duck is idle)
                t_checks = (0.0, 0.08) if shape == "cylinder" else (0.0, 0.08, 0.16)
                for tk in t_checks:
                    op_t = [opos[0] + ovel[0] * tk, opos[1] + ovel[1] * tk, opos[2] + ovel[2] * tk]
                    if shape == "cylinder":
                        r_cyl = float(ob.get("radius", 0.108))
                        if pt[2] < float(ob.get("z_max", 0.266)) and math.hypot(pt[0] - op_t[0], pt[1] - op_t[1]) < r_cyl:
                            return True
                    else:
                        r = float(ob.get("radius", 0.075)) + margin + 0.02
                        if self._dist3(pt, op_t) < r:
                            return True
            return False

        obstacle = obs.get("obstacle", {})
        if not obstacle.get("active"):
            return False
        op = obstacle["pos"]
        r = float(obstacle.get("radius", 0.075)) + margin
        return self._dist3(pt, op) < r

    def _advance_skill_phase(self, task, obs, dt):
        return self.skills.advance(self, task, obs, dt)

    def tick(self, obs: Dict[str, Any], dt: float) -> ActionCommand:
        """Compute next continuous DAL ActionCommand using Kalman Tracking + JEPA CEM MPC + CBF Guardrail."""
        self.executing_task = None
        # P0: Always update 3D object Kalman tracks & velocity-extrapolated obstacle/Microduck map first!
        self._update_perception_tracks(obs, dt)
        f_obs = self._build_filtered_obs(obs, dt)
        if obs["robot"].get("state_source") == "simulation":
            f_obs["sim_objects"] = obs["objects"]

        if self.motion_blocked:
            return ActionCommand(source="estop")

        # Trigger slow-loop reflection ONLY on true instant JEPA spike (raw_spike) or physical slip!
        if self.jepa.metrics.raw_spike or f_obs["robot"].get("slip_event"):
            self._handle_jepa_surprise_reflection(f_obs, self.jepa.metrics.surprise)

        now = time.time()

        # Priority 1: Fast-loop direct nudge (already screened by JEPA Safety Gate + CBF)
        if self.nudge_target is not None:
            if now > self.nudge_until or self._dist3(f_obs["robot"]["ee_pos"], self.nudge_target) < 0.015:
                self.nudge_target = None
            else:
                plan = self.jepa.plan_action(f_obs, self.nudge_target, f_obs["robot"]["gripper"], dt=dt)
                cmd = ActionCommand(
                    dx=plan.action[0],
                    dy=plan.action[1],
                    dz=plan.action[2],
                    gripper_cmd=0.0,
                    source="fast_nudge_jepa",
                )
                return self._apply_cbf_safety_filter(cmd, f_obs, dt)

        # Priority 2: Active Skill Task via JEPA Latent CEM MPC + CBF Safety Filter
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
            status = "failed" if task.failure_reason == "REGRASP_LIMIT" else self._advance_skill_phase(task, f_obs, dt)

            # If crowded-zone eviction preempted `task`, immediately start the eviction skill on the same tick!
            if status == "evicted_preempt" and self.active_task is not None:
                task = self.active_task
                status = self._advance_skill_phase(task, f_obs, dt)

            self.executing_task = task
            if status == "done":
                goal, sample, verdict, waiting = self.skills.assess(task, f_obs)
                detail = verdict.detail
                if waiting:
                    self.verification_stats.update(last_status="VERIFY_WAIT", last_detail=detail)
                    return self._apply_cbf_safety_filter(ActionCommand(source="verify_wait"), f_obs, dt)
                self.verification_stats["last_detail"] = detail
                if verdict.status == "UNKNOWN":
                    self.verification_stats["unknown_checks"] += 1
                    self.verification_stats["last_status"] = "UNKNOWN"
                    self.on_verification(goal, sample, verdict, True)
                    self.active_task = None
                    self.task_queue.clear()
                    self.memory.record_event("skill_unknown", detail, self.env.sim_time)
                    self.emit_voice("证据不足，无法确认任务完成。后续动作已取消。", "UNKNOWN")
                    return self._apply_cbf_safety_filter(ActionCommand(source="unverified"), f_obs, dt)
                if verdict.status == "FAIL":
                    self.verification_stats["failed_checks"] += 1
                    recovered = self._recover_verification(task, sample, detail)
                    self.on_verification(goal, sample, verdict, not recovered)
                    if recovered:
                        return self._apply_cbf_safety_filter(ActionCommand(source="idle"), f_obs, dt)
                    status = "failed"
                    task.failure_reason = f"POSTCONDITION_FAILED:{detail}"
                else:
                    self.on_verification(goal, sample, verdict, True)
                    self.verification_stats["passed_checks"] += 1
                    self.verification_stats["last_status"] = "VERIFIED_OK"
                    self.verification_stats["last_detail"] = detail
                    task.postcondition_verified = True
                    finished = task
                    self.active_task = None
                    self._log_slow("SKILL-DONE", f"后置校验通过({detail})：{finished.description}")
                    if finished.name not in ("safe_setdown", "evict_from_zone"):
                        self.memory.record_event("skill_done", finished.description, self.env.sim_time, {"verify": detail})
                    if not self.task_queue:
                        self.emit_voice(f"已验证完成：{finished.description}。", "DONE")
                    return self._apply_cbf_safety_filter(ActionCommand(source="idle"), f_obs, dt)

            if status == "failed":
                if not task.failure_reason.startswith("POSTCONDITION_FAILED:"):
                    self.on_failure(goal_for(task), task.failure_reason)
                self.task_queue.clear()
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
                return self._apply_cbf_safety_filter(ActionCommand(source="idle"), f_obs, dt)

            command = self.skills.command(task, f_obs, dt)
            if command is not None:
                return self._apply_cbf_safety_filter(command, f_obs, dt)

            if hasattr(self.env, "servo_command") and task.name in (
                    "inspect_object", "pick_object", "place_held", "pick_and_place"):
                cmd = self.env.servo_command(task, dt)
                return self._apply_cbf_safety_filter(cmd, f_obs, dt)

            plan = self.jepa.plan_action(
                f_obs,
                task.target_ee,
                task.target_gripper,
                dt=dt,
            )

            # Fragile & Risk-Adaptive Velocity Scaling:
            # Always keep fragile grasp/carry strictly damped (prevents high inertia at touch/carry);
            # move non-fragile empty-handed approaches at crisp speed for fast slip recovery!
            vel_scale = 1.0
            is_holding = f_obs["robot"].get("held_object") is not None
            t_oid = task.args.get("obj_id") or task.args.get("src_obj_id") or task.args.get("_resolved_obj_id")
            t_obj = self._get_tracked_obj(t_oid)
            is_frag_target = bool(t_obj.fragile) if t_obj is not None else False
            in_sensitive_phase = (
                is_holding
                or task.phase in ("lower", "pour_move", "pour_tilt")
                or (
                    is_frag_target
                    and (
                        task.phase == "close_grip"
                        or (task.phase == "descend_grasp" and self._dist3(f_obs["robot"]["ee_pos"], task.target_ee) < 0.085)
                    )
                )
            )
            if task.gentle_mode and in_sensitive_phase:
                vel_scale = min(vel_scale, task.speed_scale)
            elif task.name in ("execute_trajectory", "move_to_pose", "push_object"):
                vel_scale = min(1.25, max(0.30, float(task.speed_scale)))
            if plan.collision_risk > 0.25:
                vel_scale = min(vel_scale, 0.78)

            cmd = ActionCommand(
                dx=plan.action[0] * vel_scale,
                dy=plan.action[1] * vel_scale,
                dz=plan.action[2] * vel_scale,
                gripper_cmd=plan.action[3],
                tilt=task.target_tilt,
                source="jepa_mpc_gentle" if vel_scale < 0.99 else "jepa_mpc",
                push_contact=bool(task.args.get("_push_contact", False)),
            )
            return self._apply_cbf_safety_filter(cmd, f_obs, dt)

        # Priority 3: Act-Before-Finish Pre-Attention motion
        if self.pre_attend_target is not None:
            if now > self.pre_attend_until or self._dist3(f_obs["robot"]["ee_pos"], self.pre_attend_target) < 0.02:
                self.pre_attend_target = None
            else:
                plan = self.jepa.plan_action(f_obs, self.pre_attend_target, f_obs["robot"]["gripper"], dt=dt)
                cmd = ActionCommand(
                    dx=plan.action[0] * 0.7,
                    dy=plan.action[1] * 0.7,
                    dz=plan.action[2] * 0.7,
                    gripper_cmd=0.0,
                    source="fast_pre_attend",
                )
                return self._apply_cbf_safety_filter(cmd, f_obs, dt)

        return ActionCommand(source="idle")

    def snapshot(self) -> Dict[str, Any]:
        return {
            "intent_revision": self.intent_revision,
            "motion_blocked": self.motion_blocked,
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
            "perception_tracker": dict(self._perception_stats),
            "last_grounding": dict(self.last_grounding),
            "custom_skills": self.custom_skills.list_all(),
            "has_last_program": bool(self.last_executed_program),
            "fast_traces": list(self.fast_traces)[-15:],
            "slow_traces": list(self.slow_traces)[-15:],
        }
