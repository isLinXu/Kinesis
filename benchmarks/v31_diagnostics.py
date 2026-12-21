"""Post-step instrumentation. No values here are passed to the policy."""
import numpy as np
from .official.suite_libero import _drawer_info_from_region, _resolve_mujoco_pos


def failure_stage(targets, success):
    if success:
        return "success"
    if any(t["drawer"] for t in targets):
        return "drawer_partial" if max(t["travel_m"] for t in targets) > .01 else "drawer_no_travel"
    if len(targets)>1 and any(t["lift_m"]>.04 and t["grasp_steps"] for t in targets):
        return "multi_object_incomplete"
    if not any(t["contact_steps"] for t in targets):
        return "no_finger_contact"
    if not any(t["grasp_steps"] for t in targets):
        return "contact_without_bilateral_grasp"
    if not any(t["lift_m"]>.04 and t["grasp_steps"] for t in targets):
        return "grasp_without_lift"
    return "lift_without_completion"


def finger_side(body):
    if "leftfinger" in body or "finger_joint1_tip" in body:
        return "left"
    if "rightfinger" in body or "finger_joint2_tip" in body:
        return "right"
    return ""


class Diagnostics:
    def __init__(self, env):
        self.env = env
        self.targets = []
        sim = env.sim
        self.sides = []
        for i in range(sim.model.ngeom):
            body = sim.model.body_id2name(sim.model.geom_bodyid[i]) or ""
            self.sides.append((body, finger_side(body)))
        for predicate in env.env.parsed_problem["goal_state"]:
            op, src = predicate[:2]
            drawer = op.lower() == "open"
            info = _drawer_info_from_region(sim, src) if drawer else None
            pos = info["handle_pos"] if drawer else _resolve_mujoco_pos(env.env, src)
            prefix = src.split("_middle_region")[0]+"_cabinet_middle" if drawer else src
            if pos is None or not any(name.startswith(prefix) for name, _ in self.sides):
                raise ValueError(f"Cannot locate diagnostic target {src}")
            self.targets.append(dict(name=src, drawer=drawer, prefix=prefix,
                start=float(info["q"] if drawer else pos[2]), min_distance_m=10.,
                contact_steps=0, grasp_steps=0, first_contact=None, first_grasp=None,
                lift_m=0., travel_m=0.))
        if not self.targets:
            raise ValueError("Empty BDDL goal")
        if not all(any(s==side for _,s in self.sides) for side in ("left","right")):
            raise ValueError("Unknown finger geometry")

    def update(self, obs, step):
        sim = self.env.sim
        contacts = []
        for i in range(sim.data.ncon):
            c = sim.data.contact[i]
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if self.sides[a][1]:
                    contacts.append((self.sides[a][1], self.sides[b][0]))
        for t in self.targets:
            sides = {s for s,b in contacts if b.startswith(t["prefix"])}
            if sides:
                t["contact_steps"] += 1
                t["first_contact"] = t["first_contact"] or step
            if len(sides)==2:
                t["grasp_steps"] += 1
                t["first_grasp"] = t["first_grasp"] or step
            if t["drawer"]:
                info = _drawer_info_from_region(sim,t["name"])
                pos = info["handle_pos"]
                t["travel_m"] = max(t["travel_m"], t["start"]-info["q"])
            else:
                pos = _resolve_mujoco_pos(self.env.env,t["name"])
                if t["grasp_steps"]:
                    t["lift_m"] = max(t["lift_m"],float(pos[2])-t["start"])
            t["min_distance_m"] = min(t["min_distance_m"],float(np.linalg.norm(obs["robot0_eef_pos"]-pos)))
