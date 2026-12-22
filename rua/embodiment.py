"""Unified Device Abstraction Layer (DAL) & Built-in 3D Tabletop Robot Simulator.

Unified Device Abstraction Layer (DAL): higher layers (Omni Full-Duplex,
Dual-Speed Agent, Action-Conditioned JEPA) talk strictly to `RobotAdapter` primitives,
allowing seamless migration from the built-in 3D physics sim to LIBERO/MuJoCo or ROS2.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .franka_kinematics import BASE_POS, BASE_YAW, FrankaPandaKinematics


@dataclass
class SceneObject:
    obj_id: str
    name_zh: str
    name_en: str
    aliases: List[str]
    color_name: str
    hex_color: str
    shape: str  # "mug" | "cube" | "bottle" | "glass" | "sphere"
    pos: List[float]  # [x, y, z] center in meters
    vel: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    radius: float = 0.036
    height: float = 0.075
    mass: float = 0.3
    fragile: bool = False
    grasped: bool = False
    zone: Optional[str] = None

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
        }


@dataclass
class WorkspaceZone:
    zone_id: str
    name_zh: str
    name_en: str
    aliases: List[str]
    center: List[float]  # [x, y, 0.0]
    size: List[float]  # [width_x, depth_y]
    hex_color: str

    def contains(self, pos: List[float]) -> bool:
        return (
            abs(pos[0] - self.center[0]) <= self.size[0] * 0.55
            and abs(pos[1] - self.center[1]) <= self.size[1] * 0.55
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.zone_id,
            "name_zh": self.name_zh,
            "name_en": self.name_en,
            "center": list(self.center),
            "size": list(self.size),
            "hex_color": self.hex_color,
        }


@dataclass
class DynamicObstacle:
    active: bool = False
    pos: List[float] = field(default_factory=lambda: [0.05, 0.04, 0.16])
    radius: float = 0.075
    label: str = "动态障碍 / 人类手部侵入"
    oscillate: bool = False
    base_pos: List[float] = field(default_factory=lambda: [0.05, 0.04, 0.16])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "active": self.active,
            "pos": [round(v, 4) for v in self.pos],
            "radius": self.radius,
            "label": self.label,
            "oscillate": self.oscillate,
        }


@dataclass
class ActionCommand:
    """Standardized 4D continuous end-effector delta command (+ optional wrist tilt & contact push)."""

    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    gripper_cmd: float = 0.0  # -1 close, 0 hold, +1 open (or target delta)
    tilt: float = 0.0  # wrist pour tilt radians
    source: str = "idle"  # "jepa_mpc" | "fast_reflex" | "manual" | "estop"
    push_contact: bool = False  # Enable physical non-prehensile push/tap impulse on ungrasped objects


class RobotAdapter(ABC):
    """Unified Device Abstraction Layer for embodied robots."""

    @abstractmethod
    def reset(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def step(self, cmd: ActionCommand, dt: float) -> Dict[str, Any]:
        ...

    @abstractmethod
    def get_observation(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def emergency_stop(self, keep_grip: bool = True) -> Dict[str, Any]:
        ...

    @abstractmethod
    def inject_disturbance(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        ...


class SimTabletopAdapter(RobotAdapter):
    """Built-in 3D 6-DOF tabletop manipulator physics & kinematics simulator."""

    TABLE_X_BOUNDS = (-0.52, 0.52)
    TABLE_Y_BOUNDS = (-0.32, 0.32)
    EE_Z_BOUNDS = (0.045, 0.52)

    BASE_POS = (float(BASE_POS[0]), float(BASE_POS[1]), float(BASE_POS[2]))
    PHYSICS_VERSION = 2
    physics_version = PHYSICS_VERSION
    PUSH_RADIUS = .052
    VELOCITY_RESPONSE = 16.0
    MAX_EE_SPEED = 0.52  # m/s

    def __init__(self) -> None:
        self.sim_time: float = 0.0
        self.ee_pos: List[float] = [0.0, -0.02, 0.30]
        self.ee_vel: List[float] = [0.0, 0.0, 0.0]
        self.wrist_tilt: float = 0.0
        self.gripper: float = 1.0  # 1.0 = open (0.04m), 0.0 = closed (0.008m)
        self.grip_force: float = 0.0
        self.held_object_id: Optional[str] = None
        self.estop_active: bool = False
        self.collision_warning: bool = False
        self.min_obstacle_clearance: float = 1.0
        self.slip_event: bool = False
        self.last_disturbance_ts: float = 0.0

        self.kin = FrankaPandaKinematics()
        self.zones: Dict[str, WorkspaceZone] = {}
        self.objects: Dict[str, SceneObject] = {}
        self.obstacle: DynamicObstacle = DynamicObstacle()
        self.joints_3d: Dict[str, List[float]] = {}
        self.joint_angles: List[float] = [0.0] * 7
        self.wrist_cam_pos: List[float] = [0.0, 0.0, 0.35]

        self.reset()

    def reset(self) -> Dict[str, Any]:
        self.sim_time = 0.0
        self.ee_pos = [0.0, -0.02, 0.30]
        self.ee_vel = [0.0, 0.0, 0.0]
        self.wrist_tilt = 0.0
        self.gripper = 1.0
        self.grip_force = 0.0
        self.held_object_id = None
        self.estop_active = False
        self.collision_warning = False
        self.min_obstacle_clearance = 1.0
        self.slip_event = False

        self.zones = {
            "tray_a": WorkspaceZone(
                zone_id="tray_a",
                name_zh="A区托盘",
                name_en="Tray A",
                aliases=["tray_a", "tray a", "tray eight", "a区", "托盘", "蓝色托盘", "a区托盘", "tray", "右侧托盘"],
                center=[0.33, 0.14, 0.0],
                size=[0.21, 0.18],
                hex_color="#38bdf8",
            ),
            "coaster_b": WorkspaceZone(
                zone_id="coaster_b",
                name_zh="B区杯垫",
                name_en="Coaster B",
                aliases=["coaster_b", "coaster b", "coaster v", "coaster bee", "b区", "杯垫", "紫色杯垫", "b区杯垫", "coaster", "茶垫"],
                center=[0.33, -0.11, 0.0],
                size=[0.18, 0.17],
                hex_color="#a855f7",
            ),
            "recycle_c": WorkspaceZone(
                zone_id="recycle_c",
                name_zh="C区回收盒",
                name_en="Recycle Bin C",
                aliases=["recycle_c", "recycle bin", "bin c", "recycle", "bin", "trash", "c区", "回收", "回收盒", "回收区", "垃圾盒", "左侧盒"],
                center=[-0.35, -0.14, 0.0],
                size=[0.19, 0.17],
                hex_color="#10b981",
            ),
        }

        self.objects = {
            "red_mug": SceneObject(
                obj_id="red_mug",
                name_zh="红色马克杯",
                name_en="Red Mug",
                aliases=["red_mug", "red mug", "red cup", "mug", "红杯", "红杯子", "红色杯子", "红色马克杯", "马克杯", "杯子"],
                color_name="red",
                hex_color="#ef4444",
                shape="mug",
                pos=[-0.23, 0.09, 0.044],
                radius=0.040,
                height=0.088,
                mass=0.35,
                fragile=True,
            ),
            "blue_cube": SceneObject(
                obj_id="blue_cube",
                name_zh="蓝色方块",
                name_en="Blue Cube",
                aliases=["blue_cube", "blue cube", "blue block", "cube", "block", "蓝块", "蓝色方块", "蓝色积木", "方块", "积木"],
                color_name="blue",
                hex_color="#3b82f6",
                shape="cube",
                pos=[-0.05, 0.17, 0.032],
                radius=0.034,
                height=0.064,
                mass=0.25,
                fragile=False,
            ),
            "green_bottle": SceneObject(
                obj_id="green_bottle",
                name_zh="绿色饮料瓶",
                name_en="Green Bottle",
                aliases=["green_bottle", "green bottle", "bottle", "绿瓶", "绿瓶子", "绿色瓶子", "绿色饮料瓶", "饮料瓶", "瓶子"],
                color_name="green",
                hex_color="#22c55e",
                shape="bottle",
                pos=[0.10, 0.16, 0.058],
                radius=0.032,
                height=0.116,
                mass=0.40,
                fragile=False,
            ),
            "yellow_glass": SceneObject(
                obj_id="yellow_glass",
                name_zh="黄色玻璃杯",
                name_en="Yellow Glass",
                aliases=["yellow_glass", "yellow glass", "yellow cup", "glass", "黄杯", "黄杯子", "黄色玻璃杯", "玻璃杯"],
                color_name="yellow",
                hex_color="#eab308",
                shape="glass",
                pos=[-0.16, -0.09, 0.046],
                radius=0.035,
                height=0.092,
                mass=0.28,
                fragile=True,
            ),
            "orange_apple": SceneObject(
                obj_id="orange_apple",
                name_zh="橙色苹果",
                name_en="Orange Apple",
                aliases=["orange_apple", "orange apple", "apple", "orange", "fruit", "苹果", "橙子", "橙色苹果", "水果"],
                color_name="orange",
                hex_color="#f97316",
                shape="sphere",
                pos=[0.04, -0.04, 0.034],
                radius=0.034,
                height=0.068,
                mass=0.20,
                fragile=False,
            ),
        }

        self.obstacle = DynamicObstacle(active=False, pos=[0.06, 0.05, 0.17], base_pos=[0.06, 0.05, 0.17], radius=0.075)
        self.kin.reset()
        self._update_zones()
        self._solve_ik(iters=14)
        return self.get_observation()

    def _update_zones(self) -> None:
        for obj in self.objects.values():
            obj.zone = None
            if not obj.grasped and obj.pos[2] <= obj.height * 0.5 + 0.09:
                for z in self.zones.values():
                    if z.contains(obj.pos):
                        obj.zone = z.zone_id
                        break

    def _solve_ik(self, iters: int = 6) -> None:
        """Solve exact 7-DOF Franka Emika Panda IK matching panda.xml visual meshes."""
        q, fk = self.kin.solve_ik(self.ee_pos, wrist_tilt=self.wrist_tilt, iters=iters)
        self.tcp_rotation = fk["tcp_rot"]
        self.joint_angles = [round(float(v), 5) for v in q]
        self.wrist_cam_pos = [round(float(v), 4) for v in fk["wrist_cam_pos"]]

        lp = fk["link_positions"]
        tcp = fk["tcp_pos"]
        self.joints_3d = {
            "base": [round(float(v), 4) for v in lp["base"]],
            "shoulder": [round(float(v), 4) for v in lp["link1"]],
            "elbow": [round(float(v), 4) for v in lp["link4"]],
            "wrist": [round(float(v), 4) for v in lp["link7"]],
            "ee": [round(float(v), 4) for v in tcp],
        }

    def emergency_stop(self, keep_grip: bool = True) -> Dict[str, Any]:
        """Immediate safe halt: zero velocity while preserving grasp on fragile objects."""
        self.estop_active = True
        self.ee_vel = [0.0, 0.0, 0.0]
        if not keep_grip and self.held_object_id:
            self._release_held()
        return {"estop": True, "held_object": self.held_object_id}

    def clear_estop(self) -> None:
        self.estop_active = False

    def _release_held(self) -> None:
        if self.held_object_id and self.held_object_id in self.objects:
            obj = self.objects[self.held_object_id]
            obj.grasped = False
            obj.vel = [self.ee_vel[0] * 0.25, self.ee_vel[1] * 0.25, 0.0]
        self.held_object_id = None
        self.grip_force = 0.0

    def _attempt_grasp(self) -> Optional[str]:
        if self.held_object_id is not None:
            return self.held_object_id
        best_id: Optional[str] = None
        best_dist = 0.088
        for oid, obj in self.objects.items():
            # Gripper aligns around upper-center of object
            target_z = obj.pos[2] + obj.height * 0.15
            d = math.sqrt(
                (self.ee_pos[0] - obj.pos[0]) ** 2
                + (self.ee_pos[1] - obj.pos[1]) ** 2
                + (self.ee_pos[2] - target_z) ** 2
            )
            if d < best_dist:
                best_dist = d
                best_id = oid
        if best_id is not None:
            obj = self.objects[best_id]
            obj.grasped = True
            obj.vel = [0.0, 0.0, 0.0]
            self.held_object_id = best_id
            self.grip_force = 0.72 if obj.fragile else 0.88
            return best_id
        return None

    def step(self, cmd: ActionCommand, dt: float) -> Dict[str, Any]:
        self.sim_time += dt
        self.slip_event = False

        # Dynamic obstacle smooth motion if enabled
        if self.obstacle.active and self.obstacle.oscillate:
            self.obstacle.pos[0] = self.obstacle.base_pos[0] + 0.07 * math.sin(self.sim_time * 1.4)
            self.obstacle.pos[1] = self.obstacle.base_pos[1] + 0.05 * math.cos(self.sim_time * 1.1)

        if self.estop_active:
            self.ee_vel = [v * 0.3 for v in self.ee_vel]
        else:
            # Smoothly track desired delta within physical speed limit
            raw_speed = math.sqrt(cmd.dx ** 2 + cmd.dy ** 2 + cmd.dz ** 2) / max(dt, 1e-3)
            scale = 1.0
            if raw_speed > self.MAX_EE_SPEED:
                scale = self.MAX_EE_SPEED / raw_speed
            vx = (cmd.dx * scale) / max(dt, 1e-3)
            vy = (cmd.dy * scale) / max(dt, 1e-3)
            vz = (cmd.dz * scale) / max(dt, 1e-3)

            # First-order physical inertia lag
            alpha = min(1.0, dt * self.VELOCITY_RESPONSE)
            self.ee_vel[0] += (vx - self.ee_vel[0]) * alpha
            self.ee_vel[1] += (vy - self.ee_vel[1]) * alpha
            self.ee_vel[2] += (vz - self.ee_vel[2]) * alpha

            self.ee_pos[0] = max(self.TABLE_X_BOUNDS[0], min(self.TABLE_X_BOUNDS[1], self.ee_pos[0] + self.ee_vel[0] * dt))
            self.ee_pos[1] = max(self.TABLE_Y_BOUNDS[0], min(self.TABLE_Y_BOUNDS[1], self.ee_pos[1] + self.ee_vel[1] * dt))
            self.ee_pos[2] = max(self.EE_Z_BOUNDS[0], min(self.EE_Z_BOUNDS[1], self.ee_pos[2] + self.ee_vel[2] * dt))

            # Wrist tilt smoothing
            self.wrist_tilt += (cmd.tilt - self.wrist_tilt) * min(1.0, dt * 10.0)

            # Gripper actuation (suppress accidental grasp while performing non-prehensile push_contact!)
            if abs(cmd.gripper_cmd) > 1e-3:
                self.gripper = max(0.0, min(1.0, self.gripper + cmd.gripper_cmd * dt * 3.8))
                if self.gripper < 0.38 and self.held_object_id is None and not cmd.push_contact:
                    self._attempt_grasp()
                elif self.gripper > 0.62 and self.held_object_id is not None:
                    self._release_held()

        # Obstacle repulsion / safety clearance check
        self.collision_warning = False
        self.min_obstacle_clearance = 1.0
        if self.obstacle.active:
            odx = self.ee_pos[0] - self.obstacle.pos[0]
            ody = self.ee_pos[1] - self.obstacle.pos[1]
            odz = self.ee_pos[2] - self.obstacle.pos[2]
            odist = math.sqrt(odx * odx + ody * ody + odz * odz)
            clearance = odist - (self.obstacle.radius + 0.04)
            self.min_obstacle_clearance = round(clearance, 4)
            if clearance < 0.045:
                self.collision_warning = True
            if clearance < 0.0 and odist > 1e-5:
                # Hard safety pushback so arm never penetrates human hand / obstacle
                push = -clearance + 0.005
                self.ee_pos[0] += (odx / odist) * push
                self.ee_pos[1] += (ody / odist) * push
                self.ee_pos[2] = max(self.EE_Z_BOUNDS[0], self.ee_pos[2] + (odz / odist) * push)

        # Update object physics (grasped follow + non-prehensile push contact + gravity + stacking support)
        ee_lat_speed = math.hypot(self.ee_vel[0], self.ee_vel[1])
        allow_push = bool(cmd.push_contact) and self.held_object_id is None and not self.estop_active
        for oid, obj in self.objects.items():
            if obj.grasped and oid == self.held_object_id:
                obj.pos[0] = self.ee_pos[0]
                obj.pos[1] = self.ee_pos[1]
                obj.pos[2] = max(obj.height * 0.5, self.ee_pos[2] - obj.height * 0.12)
                obj.vel = list(self.ee_vel)
            else:
                if allow_push and self.ee_pos[2] <= obj.pos[2] + obj.height * 0.65 + 0.068:
                    cdx = obj.pos[0] - self.ee_pos[0]
                    cdy = obj.pos[1] - self.ee_pos[1]
                    cdist = math.hypot(cdx, cdy)
                    contact_r = obj.radius + self.PUSH_RADIUS
                    if 1e-5 < cdist < contact_r:
                        nx, ny = cdx / cdist, cdy / cdist
                        overlap = contact_r - cdist
                        obj.pos[0] = max(self.TABLE_X_BOUNDS[0] + 0.04, min(self.TABLE_X_BOUNDS[1] - 0.04, obj.pos[0] + nx * overlap * 0.92))
                        obj.pos[1] = max(self.TABLE_Y_BOUNDS[0] + 0.04, min(self.TABLE_Y_BOUNDS[1] - 0.04, obj.pos[1] + ny * overlap * 0.92))
                        push_v = max(0.10, ee_lat_speed * 0.98)
                        obj.vel[0] = nx * push_v
                        obj.vel[1] = ny * push_v
                # Support height: table (0.0) or another object directly underneath (stacking!)
                support_z = 0.0
                for other_id, other in self.objects.items():
                    if other_id == oid or other.grasped:
                        continue
                    horiz = math.hypot(obj.pos[0] - other.pos[0], obj.pos[1] - other.pos[1])
                    if horiz >= (obj.radius + other.radius) * 0.62:
                        continue
                    top = other.pos[2] + other.height * 0.5
                    # A lateral overlap must not lift a standing bottle onto a passing cube.
                    # Retain the old centre-height rule only for legacy command traces.
                    above = (obj.pos[2] >= other.pos[2] + other.height * 0.35
                             if self.physics_version == 1 else obj.pos[2] - obj.height * 0.5 >= top - .005)
                    if above:
                        support_z = max(support_z, top)

                rest_z = support_z + obj.height * 0.5
                if obj.pos[2] > rest_z + 1e-4:
                    obj.vel[2] -= 3.2 * dt  # gentle gravity
                    obj.pos[0] += obj.vel[0] * dt
                    obj.pos[1] += obj.vel[1] * dt
                    obj.pos[2] += obj.vel[2] * dt
                    if obj.pos[2] <= rest_z:
                        obj.pos[2] = rest_z
                        obj.vel = [0.0, 0.0, 0.0]
                else:
                    obj.pos[2] = rest_z
                    obj.vel[0] *= 0.75
                    obj.vel[1] *= 0.75
                    obj.vel[2] = 0.0
                    obj.pos[0] = max(self.TABLE_X_BOUNDS[0] + 0.04, min(self.TABLE_X_BOUNDS[1] - 0.04, obj.pos[0] + obj.vel[0] * dt))
                    obj.pos[1] = max(self.TABLE_Y_BOUNDS[0] + 0.04, min(self.TABLE_Y_BOUNDS[1] - 0.04, obj.pos[1] + obj.vel[1] * dt))

        self._update_zones()
        self._solve_ik()
        return self.get_observation()

    def inject_disturbance(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate real-world physical perturbations to test JEPA surprise & replanning."""
        self.last_disturbance_ts = time.time()
        if kind == "move_object":
            obj_id = payload.get("obj_id", "red_mug")
            if obj_id not in self.objects:
                return {"ok": False, "error": f"Unknown object: {obj_id}"}
            obj = self.objects[obj_id]
            if obj.grasped:
                self._release_held()
                self.gripper = 0.85
                self.slip_event = True
            new_x = float(payload.get("x", obj.pos[0] + 0.14))
            new_y = float(payload.get("y", obj.pos[1] - 0.10))
            obj.pos[0] = max(self.TABLE_X_BOUNDS[0] + 0.05, min(self.TABLE_X_BOUNDS[1] - 0.05, new_x))
            obj.pos[1] = max(self.TABLE_Y_BOUNDS[0] + 0.05, min(self.TABLE_Y_BOUNDS[1] - 0.05, new_y))
            obj.pos[2] = obj.height * 0.5
            obj.vel = [0.0, 0.0, 0.0]
            self._update_zones()
            return {"ok": True, "kind": kind, "obj_id": obj_id, "pos": list(obj.pos)}

        if kind == "spawn_obstacle":
            active = bool(payload.get("active", True))
            self.obstacle.active = active
            if "x" in payload and "y" in payload:
                ox = max(-0.4, min(0.4, float(payload["x"])))
                oy = max(-0.24, min(0.24, float(payload["y"])))
                oz = max(0.08, min(0.32, float(payload.get("z", 0.17))))
                self.obstacle.pos = [ox, oy, oz]
                self.obstacle.base_pos = [ox, oy, oz]
            else:
                # Place obstacle near center-right corridor to block transport paths
                self.obstacle.pos = [0.07, 0.04, 0.16]
                self.obstacle.base_pos = [0.07, 0.04, 0.16]
            self.obstacle.oscillate = bool(payload.get("oscillate", True))
            return {"ok": True, "kind": kind, "obstacle": self.obstacle.to_dict()}

        if kind == "clear_obstacle":
            self.obstacle.active = False
            return {"ok": True, "kind": kind}

        if kind == "force_slip":
            if self.held_object_id and self.held_object_id in self.objects:
                oid = self.held_object_id
                obj = self.objects[oid]
                self._release_held()
                obj.pos[0] = max(-0.42, min(0.42, obj.pos[0] - 0.09))
                obj.pos[1] = max(-0.24, min(0.24, obj.pos[1] + 0.07))
                self.gripper = 0.9
                self.slip_event = True
                return {"ok": True, "kind": kind, "dropped_obj": oid}
            return {"ok": False, "error": "No object currently grasped"}

        return {"ok": False, "error": f"Unknown disturbance kind: {kind}"}

    def resolve_object(self, text: str) -> Optional[SceneObject]:
        low = text.lower()
        for obj in self.objects.values():
            for alias in obj.aliases:
                if alias in low:
                    return obj
        return None

    def resolve_zone(self, text: str) -> Optional[WorkspaceZone]:
        low = text.lower()
        for zone in self.zones.values():
            for alias in zone.aliases:
                if alias in low:
                    return zone
        return None

    def get_observation(self) -> Dict[str, Any]:
        # Realistic finger opening slide width matching panda.xml (0.008m closed -> 0.04m open)
        finger_slide = round(0.012 + 0.028 * self.gripper, 4) if self.held_object_id else round(0.004 + 0.036 * self.gripper, 4)
        return {
            "sim_time": round(self.sim_time, 3),
            "robot": {
                "model": "Franka Emika Panda (7-DOF)",
                "base_pos": list(self.BASE_POS),
                "base_yaw": round(BASE_YAW, 5),
                "ee_pos": [round(v, 4) for v in self.ee_pos],
                "ee_vel": [round(v, 4) for v in self.ee_vel],
                "gripper": round(self.gripper, 3),
                "finger_slide": finger_slide,
                "grip_force": round(self.grip_force, 3),
                "wrist_tilt": round(self.wrist_tilt, 3),
                "held_object": self.held_object_id,
                "estop": self.estop_active,
                "collision_warning": self.collision_warning,
                "min_obstacle_clearance": self.min_obstacle_clearance,
                "slip_event": self.slip_event,
                "joint_angles": self.joint_angles,
                "joints_3d": self.joints_3d,
                "wrist_cam_pos": self.wrist_cam_pos,
            },
            "cameras": {
                "exo_cam": {
                    "id": "cam_exo_zed2i",
                    "label": "EXO-CAM · ZED 2i (DROID 3rd-Person)",
                    "pos": [-0.62, 0.56, 0.58],
                    "target": [0.02, -0.02, 0.11],
                    "fov": 42,
                    "res": "640x480 RGB-D",
                },
                "wrist_cam": {
                    "id": "cam_wrist_d435i",
                    "label": "WRIST-CAM · RealSense D435i (Eye-in-Hand)",
                    "pos": self.wrist_cam_pos,
                    "fov": 62,
                    "res": "640x480 RGB-D",
                },
            },
            "objects": {oid: obj.to_dict() for oid, obj in self.objects.items()},
            "zones": {zid: z.to_dict() for zid, z in self.zones.items()},
            "obstacle": self.obstacle.to_dict(),
        }


class LiberoAdapterStub(RobotAdapter):
    """Migration stub showing how LIBERO/MuJoCo simulation plugs into Kinesis."""

    def reset(self) -> Dict[str, Any]:
        raise NotImplementedError("Connect LIBERO OffScreenRenderEnv here (see ARCHITECTURE.md §4).")

    def step(self, cmd: ActionCommand, dt: float) -> Dict[str, Any]:
        raise NotImplementedError("Map 4D ActionCommand -> LIBERO 7D OSC_POSE delta action.")

    def get_observation(self) -> Dict[str, Any]:
        raise NotImplementedError("Return agentview_image + robot0_eye_in_hand_image + eef_pos.")

    def emergency_stop(self, keep_grip: bool = True) -> Dict[str, Any]:
        raise NotImplementedError("Send zero-delta velocity action while preserving gripper torque.")

    def inject_disturbance(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("Apply MuJoCo qpos/xfrc_applied perturbation.")


class ROS2BridgeStub(RobotAdapter):
    """Migration stub showing how real ROS2 / MoveIt2 / Franka hardware plugs into Kinesis."""

    def reset(self) -> Dict[str, Any]:
        raise NotImplementedError("Publish /kinesis/home_pose trajectory via rclpy.")

    def step(self, cmd: ActionCommand, dt: float) -> Dict[str, Any]:
        raise NotImplementedError("Publish TwistStamped to /servo_node/delta_twist_cmds.")

    def get_observation(self) -> Dict[str, Any]:
        raise NotImplementedError("Subscribe /joint_states + /camera/color/image_raw + /wrist_cam.")

    def emergency_stop(self, keep_grip: bool = True) -> Dict[str, Any]:
        raise NotImplementedError("Trigger hardware safety stop service /franka_control/stop.")

    def inject_disturbance(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError("Physical disturbances occur naturally in real-world deployment.")
