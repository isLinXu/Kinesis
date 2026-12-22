"""Pure skill predicates shared by the controller and offline episode replay."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Verdict:
    status: str
    detail: str


def check(ok, detail):
    return Verdict("PASS" if ok else "FAIL", detail)


def unknown(detail):
    return Verdict("UNKNOWN", detail)


def goal_for(task):
    # Keep only physical parameters. Never serialize prompts, images or full programs.
    a = task.args
    fields = ("zone_id", "from_zone_id", "target_obj_id", "pos", "distance_m",
              "dir_xy", "_start_obj_pos", "_missed_waypoint", "_pour_attempted")
    return {**{k: a[k] for k in fields if k in a}, "name": task.name, "skill_id": task.skill_id,
            "obj_id": a.get("obj_id") or a.get("_resolved_obj_id") or a.get("src_obj_id"),
            "target_ee": list(task.target_ee)}


def evidence(goal, obs):
    robot = obs["robot"]
    objects = obs["objects"]
    zone = goal.get("zone_id") or goal.get("from_zone_id")
    return dict(source=robot.get("state_source", "simulation"),
                held=robot.get("held_object"), ee=robot["ee_pos"], grip=robot["gripper"],
                obj=objects.get(goal["obj_id"]), target=objects.get(goal.get("target_obj_id")),
                zone=obs.get("zones", {}).get(zone))


def fresh(obj):
    return bool(obj and obj.get("visible", True) and not obj.get("missing_ticks")
                and not obj.get("outlier_streak") and len(obj.get("pos", [])) == 3
                and all(math.isfinite(x) for x in obj["pos"]))


def push_errors(goal, pos):
    start = goal["_start_obj_pos"]
    u, v = goal["dir_xy"]
    length = math.hypot(u, v)
    dx, dy = pos[0] - start[0], pos[1] - start[1]
    return ((dx*u + dy*v)/length - goal["distance_m"], abs(dx*v - dy*u)/length)


def verify(goal, sample):
    name = goal["name"]
    held, obj = sample["held"], sample["obj"]
    if not sample.get("source"):
        return unknown("missing_state_source")
    if sample["source"] in ("simulation", "franka_feedback") and name in ("move_home", "move_to_pose", "execute_trajectory"):
        # Only the measured TCP position can support an endpoint check here.
        err = math.dist(sample["ee"], goal["target_ee"])
        return check(not goal.get("_missed_waypoint") and err <= .03, f"endpoint_m={err:.4f}")
    if sample["source"] != "simulation":
        # The twin still supplies object poses even when real arm feedback is available.
        return unknown("no_independent_hardware_evidence")
    if goal.get("_pour_attempted"):
        return unknown("contents_not_observed")
    if name in ("release_gripper", "safe_setdown"):
        return check(held is None and sample["grip"] > .72, "gripper_release")
    if not fresh(obj):
        return unknown("missing_or_stale_target")
    pos = obj["pos"]
    if name == "pick_object":
        return check(held == goal["obj_id"] and pos[2] > obj["height"]/2 + .025, "lifted")
    if name == "inspect_object":
        return check(math.dist(sample["ee"], goal["target_ee"]) <= .03, "inspection_pose")
    inside = None
    if goal.get("zone_id") or goal.get("from_zone_id"):
        zone = sample["zone"]
        if not zone:
            return unknown("missing_zone")
        inside = all(abs(pos[i]-zone["center"][i]) <= zone["size"][i]*.55 for i in (0, 1))
    if name == "push_object":
        start, direction = goal.get("_start_obj_pos"), goal.get("dir_xy")
        distance = goal.get("distance_m")
        if (not start or len(start) < 2 or not direction or len(direction) != 2
                or not distance or distance <= 0 or not math.hypot(*direction)
                or not all(math.isfinite(x) for x in (*start, *direction, distance))):
            return unknown("missing_push_geometry")
        err, lateral = push_errors(goal, pos)
        if not obj.get("vel") or not all(math.isfinite(x) for x in obj["vel"]):
            return unknown("missing_velocity")
        if math.hypot(*obj["vel"]) > .025:
            return unknown("still_moving")
        return check(held is None and abs(err) <= .02 and lateral <= .015 and inside is not False,
                     f"along_error_m={err:.4f},lateral_m={lateral:.4f}")
    if name in ("evict_from_zone", "pick_and_place", "place_held"):
        if inside is None:
            return unknown("missing_zone")
        return check(held is None and inside == (name != "evict_from_zone"), f"inside={inside}")
    if name == "stack_object":
        target = sample["target"]
        if not fresh(target):
            return unknown("missing_support")
        offset = math.dist(pos[:2], target["pos"][:2])
        gap = pos[2] - target["pos"][2] - (target["height"] + obj["height"])/2
        return check(held is None and offset < (obj["radius"]+target["radius"])*.62
                     and abs(gap) < .015, f"support_gap_m={gap:.4f}")
    if name == "place_at_pos" and goal.get("pos"):
        err = math.dist(pos[:2], goal["pos"][:2])
        return check(held is None and err <= .075, f"placement_error_m={err:.4f}")
    return unknown("no_predicate")
