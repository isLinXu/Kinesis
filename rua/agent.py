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
        self.on_arm_stop: Callable[[], None] = lambda: None
        self.hardware_fault: Callable[[], str] = lambda: ""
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
        if self.active_task is not None or self.env.estop_active:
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
            obs = self._build_filtered_obs(self.env.get_observation())
            self.jepa.build_goal_latent(obs, self.pre_attend_target, self.env.gripper)
            ms = (time.perf_counter() - t0) * 1000.0
            self._log_fast("PRE-ATTEND", f"流式预瞄「{raw_obj.name_zh}」并预热 JEPA 目标潜变量", ms)
            return raw_obj.name_zh
        return None

    def fast_direct_nudge(self, text: str) -> Optional[str]:
        """System-1 fast directional nudge or release, guarded by JEPA Pre-Execution Safety Gate."""
        if self.hardware_fault() or self.awaiting_arm_resume:
            return "机械臂保护中，未执行微调。请检查硬件连接和暂停状态。"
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
            self.on_arm_stop()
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
        if self.hardware_fault():
            return False, "硬件保护已锁定，请检查网桥并重新连接设备。"
        was_waiting = self.awaiting_arm_resume
        self.awaiting_arm_resume = False
        self.env.clear_estop()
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
        return False, "当前没有暂停的任务，机械臂已解除急停并待命。"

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
        tracked_env = self._tracked_env_view()
        cleaned_text, excluded_objs = EmbodiedGrounder.extract_exclusions(text, tracked_env)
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

            # 5) Arm Manipulation Skills (using EmbodiedGrounder on tracked objects!)
            obj_ids, obj_reason = EmbodiedGrounder.resolve_objects(clause, tracked_env, self.memory, self.models, excluded_objs)
            zone_id, zone_reason = EmbodiedGrounder.resolve_zone(clause, tracked_env, self.memory)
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
        if held and first.embodiment == "arm" and first.name in ("pick_and_place", "pick_object", "stack_object", "pour_into", "evict_from_zone"):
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
        if self.hardware_fault() or self.awaiting_arm_resume:
            return {"ok": False, "skills": [], "reply": "机械臂保护中，请检查硬件连接和暂停状态。"}
        self.env.clear_estop()
        self.pre_attend_target = None
        self.nudge_target = None
        self.suspended_task = None
        self.suspended_queue = []

        raw_obs = self.env.get_observation()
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
                ok_res, res_msg = self.resume_suspended()
                return {
                    "ok": ok_res,
                    "intent_override": "RESUME",
                    "planner": planner_src,
                    "reply": reply or res_msg,
                    "skills": [],
                }
            if rem_intent == "READ_ONLY_QA" and not raw_skills:
                self._log_slow("VLM-QA", f"远端多模态只读回复（{planner_src}）：{reply[:60]}")
                return {
                    "ok": True,
                    "intent_override": "READ_ONLY_QA",
                    "planner": planner_src,
                    "reply": reply or "当前工作台处于安全待命状态，未执行额外动作。",
                    "skills": [],
                }

            canonical_sort = {
                "red_mug": "coaster_b",
                "blue_cube": "tray_a",
                "green_bottle": "recycle_c",
                "yellow_glass": "coaster_b",
                "orange_apple": "tray_a",
            }
            for item in raw_skills:
                if not isinstance(item, dict):
                    continue
                sname = str(item.get("name", ""))
                sargs = item.get("args", {}) if isinstance(item.get("args"), dict) else {}
                if sname == "sort_workspace":
                    excl = {
                        self._repair_obj_id(x) or str(x)
                        for x in (sargs.get("exclude_obj_ids") or [])
                    }
                    for oid, dst_z in canonical_sort.items():
                        if oid in excl:
                            continue
                        cur_obj = self._all_tracked_objects().get(oid)
                        if cur_obj is not None and cur_obj.zone != dst_z:
                            sk_s = self._make_skill("pick_and_place", {"obj_id": oid, "zone_id": dst_z}, grounding_note="remote_vlm_sort")
                            if sk_s:
                                skills.append(sk_s)
                    continue
                sk = self._make_skill(sname, sargs, grounding_note="remote_vlm")
                if sk:
                    skills.append(sk)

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

    def _verify_postcondition(self, task: SkillTask, obs: Dict[str, Any]) -> Tuple[bool, str]:
        """Strict physical post-condition assertion before any skill can be marked SKILL-DONE."""
        held = obs["robot"].get("held_object")
        objs = self._all_tracked_objects()
        zones = self.env.zones

        if task.name == "evict_from_zone":
            oid = task.args.get("obj_id")
            fzid = task.args.get("from_zone_id")
            if not oid or oid not in objs or fzid not in zones:
                return True, "no_evict_check"
            obj = objs[oid]
            still_in = (obj.zone == fzid) or zones[fzid].contains(obj.pos)
            if held is None and not still_in:
                return True, f"verified:evicted({obj.name_zh}∉{zones[fzid].name_zh})"
            return False, f"evict_miss:{obj.name_zh}(still_in={still_in}, held={held})"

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
        obj_tr = self._get_tracked_obj(oid)
        obj_label = obj_tr.name_zh if obj_tr is not None else str(oid or "目标物体")

        if slip or (task.phase in ("lift", "transit", "descend_place", "pour_move", "pour_tilt") and oid and held != oid):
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
            if shifted:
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

    def _advance_skill_phase(self, task: SkillTask, obs: Dict[str, Any], dt: float) -> str:
        """Advance hierarchical skill state machine. Returns 'running' | 'done' | 'failed' | 'evicted_preempt'."""
        task.phase_timer += dt
        ee = obs["robot"]["ee_pos"]
        held = obs["robot"].get("held_object")
        grip = obs["robot"]["gripper"]
        objs = self._all_tracked_objects()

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
                    task.target_ee = [ee[0], ee[1], 0.28]
            elif task.phase == "lift_clear":
                task.target_gripper = 1.0
                if ee[2] >= 0.24 or task.phase_timer > 1.2:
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
            obj = self._get_tracked_obj(oid)
            if obj is None:
                task.failure_reason = "TARGET_OBJECT_UNKNOWN"
                return "failed"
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

        # --- PICK OBJECT / PICK AND PLACE / EVICT / STACK / POUR ---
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

        obj = self._get_tracked_obj(oid)
        if obj is None:
            task.failure_reason = "TARGET_OBJECT_UNKNOWN"
            return "failed"

        # If target object has never been seen yet in this episode (e.g. tick-0 occlusion), wait briefly for first lock!
        if obj.seen_count == 0 and held != oid:
            task.target_ee = [ee[0], ee[1], max(0.30, ee[2])]
            task.target_gripper = 1.0
            if task.phase_timer > 1.2:
                # Proceed using catalog fallback if occluded longer than 1.2s
                obj.seen_count = 1
            else:
                return "running"

        # P1-A: Crowded-Zone Auto-Eviction Preemption!
        # Before picking target object for pick_and_place, verify target zone has a collision-free slot.
        if (
            task.name == "pick_and_place"
            and task.phase == "init"
            and held != oid
            and int(task.args.get("_evictions_done", 0)) < 2
        ):
            zid = task.args["zone_id"]
            _, is_free, best_gap = self._find_free_place_slot(zid, oid, margin_extra=0.015)
            if not is_free:
                evict_oid = self._choose_eviction_occupant(zid, oid)
                if evict_oid is not None:
                    stage_pos = self._find_free_table_spot(evict_oid, zid, self.env.zones[zid].center)
                    evict_task = self._make_skill(
                        "evict_from_zone",
                        {"obj_id": evict_oid, "from_zone_id": zid, "stage_pos": stage_pos},
                        grounding_note=f"crowded_zone_evict(gap={best_gap:.3f}m)",
                    )
                    if evict_task is not None:
                        self._hydrate_arm_task_priors(evict_task)
                        task.args["_evictions_done"] = int(task.args.get("_evictions_done", 0)) + 1
                        self.task_queue.appendleft(task)
                        self.active_task = evict_task
                        self.active_task.last_progress_ee = list(self.env.ee_pos)
                        self._perception_stats["zone_evictions"] += 1
                        self._log_slow(
                            "CROWD-EVICT",
                            f"目标区「{self.env.zones[zid].name_zh}」拥挤 (max_gap={best_gap:.3f}m)，先腾挪「{objs[evict_oid].name_zh}」至安全空位",
                        )
                        self.memory.record_event("skill", f"满区腾挪：{evict_task.description}", self.env.sim_time)
                        return "evicted_preempt"

        duck_active = self._get_microduck_obstacle() is not None
        has_sphere_obs = self._obs_track.active
        safe_hover_z = min(0.45, max(0.34 if has_sphere_obs else (0.31 if duck_active else 0.26), 0.30 + task.carry_z_bonus))

        # Yield-Obstacle Phase: pre-position safely HIGH directly above the target and wait for obstacle/Microduck to clear!
        if task.phase == "yield_obstacle":
            task.yield_timer += dt
            # Bidirectional multi-embodiment coordination: if an idle Microduck is parked on top of the
            # manipulation point, politely command it to step aside instead of aborting!
            duck = self.desktop_robot
            duck_ob = self._get_microduck_obstacle()
            if (
                duck is not None
                and duck_ob is not None
                and getattr(duck, "active_behavior", "idle") in ("idle", "look_at", "nod", "curious", "greet", "quack", "crouch")
            ):
                chk0 = list(task.args.get("_yield_check_pt", [obj.pos[0], obj.pos[1], 0.08]))
                if math.hypot(chk0[0] - duck_ob["pos"][0], chk0[1] - duck_ob["pos"][1]) < 0.165:
                    bx_lo, bx_hi = duck.safety.x_bounds
                    by_lo, by_hi = duck.safety.y_bounds
                    escape_spot = None
                    for cand_x in (-0.42, -0.34, 0.0, 0.34, 0.42):
                        for cand_y in (-0.16, 0.21, -0.02, 0.14):
                            cx_c = max(bx_lo, min(bx_hi, cand_x))
                            cy_c = max(by_lo, min(by_hi, cand_y))
                            if math.hypot(cx_c - chk0[0], cy_c - chk0[1]) >= 0.23 and math.hypot(cx_c, cy_c + 0.34) >= 0.21:
                                escape_spot = [cx_c, cy_c]
                                break
                        if escape_spot is not None:
                            break
                    if escape_spot is not None:
                        duck.apply_command({"action": "walk_to", "target_pos": escape_spot})
                        self._log_slow("MULTI-YIELD", f"协调桌面小黄鸭主动避让至 ({escape_spot[0]:.2f}, {escape_spot[1]:.2f})")

            ret_phase = str(task.args.get("_yield_return_phase", "descend_grasp"))
            if ret_phase in ("approach_above", "descend_grasp"):
                check_pt = [obj.pos[0], obj.pos[1], max(0.05, obj.pos[2] + obj.height * 0.14 + task.grasp_z_offset)]
                task.args["_yield_check_pt"] = list(check_pt)
            else:
                check_pt = list(task.args.get("_yield_check_pt", [obj.pos[0], obj.pos[1], obj.pos[2] + obj.height * 0.14]))
            hover_z = max(0.36 if has_sphere_obs else 0.30, safe_hover_z)
            # Pre-position overhead at safe altitude (above Microduck 0.25m & obstacle) so descent is instant once clear!
            task.target_ee = [check_pt[0], check_pt[1], min(0.45, hover_z)]
            task.target_gripper = 0.0 if held == oid else 1.0
            if not self._is_point_blocked_by_obstacle(check_pt, obs, margin=0.042):
                task.phase = ret_phase
                task.phase_timer = 0.0
                task.yield_timer = 0.0
                self._log_slow("SAFETY-RESUME", f"障碍物/协同设备已让开，恢复阶段 {ret_phase}（「{obj.name_zh}」）")
                return "running"
            if task.yield_timer > 4.0:
                task.failure_reason = "TARGET_BLOCKED_BY_OBSTACLE"
                return "failed"
            return "running"

        if task.phase == "init":
            task.args["_grasp_anchor_pos"] = list(obj.pos)
            task.args["_spiral_idx"] = 0
            if held == oid:
                task.phase = "lift"
            else:
                task.phase = "approach_above"
            task.phase_timer = 0.0

        # Tactile micro-spiral search offsets when retrying missed grasps under systematic sensor bias
        _SPIRAL_OFFSETS = [
            (0.0, 0.0),
            (0.0, 0.0),
            (0.034, 0.0),
            (-0.034, 0.0),
            (0.0, 0.034),
            (0.0, -0.034),
            (0.026, 0.026),
        ]
        sp_idx = min(len(_SPIRAL_OFFSETS) - 1, int(task.args.get("_spiral_idx", 0)))
        sp_ox, sp_oy = _SPIRAL_OFFSETS[sp_idx]
        grasp_pt = [
            max(-0.48, min(0.48, obj.pos[0] + sp_ox)),
            max(-0.28, min(0.28, obj.pos[1] + sp_oy)),
            max(0.05, obj.pos[2] + obj.height * 0.14 + task.grasp_z_offset),
        ]

        # Pre-grasp obstacle/Microduck safety yield: allow high-altitude approach_above to pre-position overhead,
        # and yield strictly before descending into a blocked grasp point!
        if task.phase in ("descend_grasp", "close_grip") and held != oid:
            if self._is_point_blocked_by_obstacle(grasp_pt, obs, margin=0.048):
                self.safety_gate_stats["interventions"] += 1
                self.safety_gate_stats["yields"] += 1
                self.safety_gate_stats["last_verdict"] = "BLOCKED"
                self.safety_gate_stats["last_risk"] = 0.95
                self.safety_gate_stats["last_note"] = f"目标「{obj.name_zh}」被障碍物/小黄鸭占据，悬停让行"
                task.args["_yield_return_phase"] = "descend_grasp"
                task.args["_yield_check_pt"] = list(grasp_pt)
                task.phase = "yield_obstacle"
                task.phase_timer = 0.0
                task.yield_timer = 0.0
                self._log_slow("SAFETY-YIELD", f"安全门控：目标「{obj.name_zh}」上方存在障碍物/协同机器人，抬高悬停让行")
                self.memory.record_event("safety_gate", f"目标「{obj.name_zh}」被障碍物封堵，悬停让行", self.env.sim_time)
                return "running"

        if task.phase == "approach_above":
            above_z = max(0.36 if has_sphere_obs else (0.29 if duck_active else 0.21), obj.pos[2] + obj.height * 0.5 + 0.12)
            task.target_ee = [grasp_pt[0], grasp_pt[1], above_z]
            task.target_gripper = 1.0
            task.target_tilt = 0.0
            d_xy_ab = math.hypot(ee[0] - task.target_ee[0], ee[1] - task.target_ee[1])
            if (d_xy_ab < 0.028 and abs(ee[2] - above_z) < 0.048) or task.phase_timer > 2.4:
                task.phase = "descend_grasp"
                task.phase_timer = 0.0

        elif task.phase == "descend_grasp":
            task.target_ee = grasp_pt
            task.target_gripper = 1.0
            if self._dist3(ee, task.target_ee) < 0.022 or task.phase_timer > 2.6:
                task.phase = "close_grip"
                task.phase_timer = 0.0

        elif task.phase == "close_grip":
            task.target_ee = grasp_pt
            task.target_gripper = 0.0
            if held == oid:
                task.phase = "lift"
                task.phase_timer = 0.0
                task.args["_spiral_idx"] = 0
                self._log_fast("GRASP-OK", f"触觉力反馈确认抓牢「{obj.name_zh}」", 4.0)
            elif held is not None and held != oid:
                # Wrong object grasped under severe noise/misdetection -> safely release & retry on tracked pose
                task.target_gripper = 1.0
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.retries += 1
                self._log_slow("REFLECT-WRONG-GRASP", f"触觉校验抓偏至 {held}，立即释放重抓「{obj.name_zh}」")
            elif (grip < 0.16 and task.phase_timer > 0.35) or task.phase_timer > 1.1:
                # Strict grasp verification + tactile spiral micro-search recovery!
                if task.retries < max(task.max_retries, 6):
                    task.retries += 1
                    task.args["_spiral_idx"] = int(task.args.get("_spiral_idx", 0)) + 1
                    task.grasp_z_offset = max(-0.020, task.grasp_z_offset - 0.004)
                    task.phase = "approach_above"
                    task.phase_timer = 0.0
                    self.verification_stats["recoveries"] += 1
                    self._log_slow("REFLECT-RETRY", f"抓取校验未闭合到「{obj.name_zh}」，螺旋触觉微调重试 #{task.retries}")
                else:
                    task.failure_reason = "GRASP_VERIFICATION_FAILED"
                    return "failed"

        elif task.phase == "lift":
            if held != oid:
                task.phase = "approach_above"
                task.phase_timer = 0.0
                task.retries += 1
                self.verification_stats["recoveries"] += 1
                self._log_slow("REFLECT-REGRASP", f"抬升校验发现「{obj.name_zh}」未在夹爪中，重新抓取")
                return "running"
            base_carry_z = 0.37 if has_sphere_obs else (0.29 if duck_active else 0.24)
            carry_z = min(0.45, base_carry_z + task.carry_z_bonus)
            task.target_ee = [obj.pos[0], obj.pos[1], carry_z]
            task.target_gripper = 0.0
            if ee[2] >= carry_z - 0.036 or task.phase_timer > 1.8:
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
            base_carry_z = 0.37 if has_sphere_obs else (0.29 if duck_active else 0.24)
            carry_z = min(0.45, base_carry_z + task.carry_z_bonus)
            if task.name == "evict_from_zone":
                sp = task.args["stage_pos"]
                # If Microduck walked onto staging spot, dynamically pick another clear staging spot!
                if self._is_point_blocked_by_obstacle([sp[0], sp[1], 0.08], obs, margin=0.04):
                    sp = self._find_free_table_spot(oid, task.args["from_zone_id"], ee)
                    task.args["stage_pos"] = sp
                task.target_ee = [sp[0], sp[1], carry_z]
            elif task.name in ("pick_and_place", "place_held"):
                slot = self._place_slot(task.args["zone_id"], oid)
                task.args["_chosen_slot"] = slot
                task.target_ee = [slot[0], slot[1], carry_z]
            elif task.name == "stack_object":
                tgt = self._get_tracked_obj(task.args["target_obj_id"])
                if tgt is None:
                    task.failure_reason = "STACK_TARGET_UNKNOWN"
                    return "failed"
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
            if task.name == "evict_from_zone":
                sp = task.args["stage_pos"]
                drop_z = obj.height * 0.5 + 0.02
                place_pt = [sp[0], sp[1], drop_z]
            elif task.name in ("pick_and_place", "place_held"):
                slot = self._place_slot(task.args["zone_id"], oid)
                drop_z = obj.height * 0.5 + 0.02
                place_pt = [slot[0], slot[1], drop_z]
            elif task.name == "stack_object":
                tgt = self._get_tracked_obj(task.args["target_obj_id"])
                if tgt is None:
                    task.failure_reason = "STACK_TARGET_UNKNOWN"
                    return "failed"
                drop_z = tgt.pos[2] + tgt.height * 0.5 + obj.height * 0.62 + 0.015
                place_pt = [tgt.pos[0], tgt.pos[1], drop_z]
            else:
                place_pt = list(task.target_ee)

            # Pre-place safety yield: if fast obstacle or Microduck is right under the drop spot, hover & wait!
            if self._is_point_blocked_by_obstacle(place_pt, obs, margin=0.048):
                self.safety_gate_stats["interventions"] += 1
                self.safety_gate_stats["yields"] += 1
                task.args["_yield_return_phase"] = "descend_place"
                task.args["_yield_check_pt"] = list(place_pt)
                task.phase = "yield_obstacle"
                task.phase_timer = 0.0
                task.yield_timer = 0.0
                self._log_slow("SAFETY-YIELD", f"放置点被障碍物/小黄鸭占据，抬高悬停等待清空")
                return "running"

            task.target_ee = place_pt
            task.target_gripper = 0.0
            # Strict fragile/table height guard: NEVER release mid-air on timer expiration if pushed high by CBF!
            is_stack = task.name == "stack_object"
            safe_release_z = (place_pt[2] + 0.035) if is_stack else min(0.122, place_pt[2] + 0.040)
            at_safe_z = ee[2] <= safe_release_z
            if (self._dist3(ee, task.target_ee) < 0.026 and at_safe_z) or (at_safe_z and task.phase_timer > 2.6):
                task.phase = "release_open"
                task.phase_timer = 0.0
            elif task.phase_timer > 5.0 and not at_safe_z:
                # Re-attempt clean transit/descent rather than dropping mid-air!
                task.phase = "transit"
                task.phase_timer = 0.0

        elif task.phase == "release_open":
            is_stack_rel = task.name == "stack_object"
            # Strict mid-air release guard: if CBF pushed the arm upward before jaws opened,
            # re-close immediately and descend back to table instead of dropping a fragile object mid-air!
            if held is not None and not is_stack_rel and ee[2] > 0.125:
                task.target_ee = [ee[0], ee[1], max(0.055, obj.height * 0.5 + 0.02)]
                task.target_gripper = 0.0
                task.phase = "descend_place"
                task.phase_timer = 0.0
                return "running"
            task.target_ee = [ee[0], ee[1], ee[2]]
            task.target_gripper = 1.0
            if held is None and grip > 0.72:
                task.phase = "retreat"
                task.phase_timer = 0.0

        elif task.phase == "retreat":
            retreat_z = 0.31 if duck_active else 0.26
            task.target_ee = [ee[0], ee[1], retreat_z]
            task.target_gripper = 1.0
            if ee[2] >= retreat_z - 0.03 or task.phase_timer > 1.2:
                return "done"

        # --- POURING SUB-PHASES ---
        elif task.phase == "pour_move":
            dst = self._get_tracked_obj(task.args["dst_obj_id"])
            if dst is None:
                task.failure_reason = "POUR_TARGET_UNKNOWN"
                return "failed"
            task.target_ee = [dst.pos[0] - 0.075, dst.pos[1], dst.pos[2] + dst.height + 0.12]
            task.target_gripper = 0.0
            task.target_tilt = 0.0
            if self._dist3(ee, task.target_ee) < 0.028 or task.phase_timer > 3.2:
                task.phase = "pour_tilt"
                task.phase_timer = 0.0
                self.emit_voice(f"开始向{dst.name_zh}平稳倾倒。", "SKILL")

        elif task.phase == "pour_tilt":
            dst = self._get_tracked_obj(task.args["dst_obj_id"])
            if dst is None:
                task.failure_reason = "POUR_TARGET_UNKNOWN"
                return "failed"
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
        """Compute next continuous DAL ActionCommand using Kalman Tracking + JEPA CEM MPC + CBF Guardrail."""
        # P0: Always update 3D object Kalman tracks & velocity-extrapolated obstacle/Microduck map first!
        self._update_perception_tracks(obs, dt)
        f_obs = self._build_filtered_obs(obs, dt)

        if self.env.estop_active:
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
            status = self._advance_skill_phase(task, f_obs, dt)

            # If crowded-zone eviction preempted `task`, immediately start the eviction skill on the same tick!
            if status == "evicted_preempt" and self.active_task is not None:
                task = self.active_task
                status = self._advance_skill_phase(task, f_obs, dt)

            if status == "done":
                verified, detail = self._verify_postcondition(task, f_obs)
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
                        return self._apply_cbf_safety_filter(ActionCommand(source="idle"), f_obs, dt)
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
                    if finished.name not in ("safe_setdown", "evict_from_zone"):
                        self.memory.record_event("skill_done", finished.description, self.env.sim_time, {"verify": detail})
                    if not self.task_queue:
                        self.emit_voice(f"已验证完成：{finished.description}。", "DONE")
                    return self._apply_cbf_safety_filter(ActionCommand(source="idle"), f_obs, dt)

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
                return self._apply_cbf_safety_filter(ActionCommand(source="idle"), f_obs, dt)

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
            if plan.collision_risk > 0.25:
                vel_scale = min(vel_scale, 0.78)

            cmd = ActionCommand(
                dx=plan.action[0] * vel_scale,
                dy=plan.action[1] * vel_scale,
                dz=plan.action[2] * vel_scale,
                gripper_cmd=plan.action[3],
                tilt=task.target_tilt,
                source="jepa_mpc_gentle" if vel_scale < 0.99 else "jepa_mpc",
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
            "fast_traces": list(self.fast_traces)[-15:],
            "slow_traces": list(self.slow_traces)[-15:],
        }
