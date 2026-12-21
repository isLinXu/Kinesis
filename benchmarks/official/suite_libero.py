"""Official LIBERO Benchmark Adapter for Kinesis (ALL 4 Official Suites = 40 BDDL Tasks).

Connects a strict RGB + proprioception + language-conditioned Kinesis-JEPA policy directly to official
`Lifelong-Robot-Learning/LIBERO`:
  - libero_spatial (10 official tasks)
  - libero_object  (10 official tasks)
  - libero_goal    (10 official tasks)
  - libero_10      (10 official long-horizon tasks)
"""

from __future__ import annotations

import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .jepa_mpc_policy import UniversalJEPAMPC

ROOT = Path(__file__).resolve().parent.parent.parent
LIBERO_REPO = ROOT / "third_party" / "LIBERO"
if LIBERO_REPO.exists() and str(LIBERO_REPO) not in sys.path:
    sys.path.insert(0, str(LIBERO_REPO))


def _resolve_mujoco_pos(env_inner, name: str) -> Optional[np.ndarray]:
    """Resolve 3D world position of any LIBERO object, fixture, or region site in MuJoCo."""
    states = getattr(env_inner, "object_states_dict", {})
    if name in states:
        try:
            st = states[name].get_geom_state()
            if st and "pos" in st:
                return np.asarray(st["pos"], dtype=np.float64).copy()
        except Exception:
            pass

    sim = env_inner.sim
    model = sim.model
    data = sim.data

    for idx, sname in enumerate(model.site_names):
        if sname == name or sname.startswith(name + "_") or name in sname:
            return data.site_xpos[idx].copy()

    for idx, bname in enumerate(model.body_names):
        if bname == name or bname == f"{name}_main" or bname.startswith(name + "_main") or name in bname:
            return data.body_xpos[idx].copy()

    return None


def _get_body_geom_stats(sim, name: str) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Return (g_min, g_max, g_mid, body_xquat_wxyz) for a MuJoCo object body."""
    model, data = sim.model, sim.data
    bid = -1
    for b in range(model.nbody):
        bn = model.body_id2name(b) or ""
        if bn == f"{name}_main" or bn == name:
            bid = b
            break
    if bid < 0:
        for b in range(model.nbody):
            bn = model.body_id2name(b) or ""
            if bn.startswith(name) and "world" not in bn:
                bid = b
                break
    if bid < 0:
        return None

    gids = [g for g in range(model.ngeom) if model.geom_bodyid[g] == bid]
    if not gids:
        p = data.body_xpos[bid].copy()
        return p, p, p, data.body_xquat[bid].copy()

    pts = np.array([data.geom_xpos[g] for g in gids], dtype=np.float64)
    g_min = pts.min(axis=0)
    g_max = pts.max(axis=0)
    g_mid = 0.5 * (g_min + g_max)
    return g_min, g_max, g_mid, data.body_xquat[bid].copy()


def _drawer_info_from_region(sim, region_name: str) -> Optional[Dict[str, Any]]:
    """Resolve exact MuJoCo drawer joint, open_dir, current qpos, and front handle position."""
    level = None
    for lv in ("top", "middle", "bottom"):
        if f"_{lv}_" in region_name or region_name.endswith(f"_{lv}"):
            level = lv
            break
    if level is None:
        return None
    cab_prefix = region_name.split(f"_{level}")[0]
    jname = f"{cab_prefix}_{level}_level"
    try:
        jid = sim.model.joint_name2id(jname)
    except Exception:
        return None

    xaxis = sim.data.xaxis[jid].copy()
    # LIBERO drawers open toward range_min (-0.16) and close toward range_max (0.0)
    open_dir = -xaxis / max(float(np.linalg.norm(xaxis)), 1e-5)
    q = float(sim.data.get_joint_qpos(jname))

    # Locate outermost front geom of the drawer body along open_dir -> exact handle bar!
    bname = f"{cab_prefix}_cabinet_{level}"
    handle_pos = None
    try:
        bid = sim.model.body_name2id(bname)
        gids = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == bid]
        if gids:
            pts = np.array([sim.data.geom_xpos[g] for g in gids], dtype=np.float64)
            projs = pts @ open_dir
            front_idx = int(np.argmax(projs))
            # Center laterally along the cabinet drawer face at the handle height!
            g_mid = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
            front_pt = pts[front_idx].copy()
            # Keep center perpendicular to open_dir, push to front handle face along open_dir
            perp = g_mid - np.dot(g_mid, open_dir) * open_dir
            handle_pos = perp + np.dot(front_pt, open_dir) * open_dir
            handle_pos[2] = g_mid[2]
    except Exception:
        pass

    return {
        "joint_name": jname,
        "joint_id": jid,
        "open_dir": open_dir,
        "q": q,
        "handle_pos": handle_pos,
    }


def _stove_knob_info(sim, name: str) -> Optional[Dict[str, Any]]:
    """Resolve flat_stove_1_button rotary joint anchor, qpos, and lever tip geom."""
    jname = f"{name}_button"
    try:
        jid = sim.model.joint_name2id(jname)
    except Exception:
        return None
    anchor = sim.data.xanchor[jid].copy()
    q = float(sim.data.get_joint_qpos(jname))
    # Find lever tip geom farthest from anchor in XY on button body
    tip = anchor + np.array([0.036, 0.0, 0.025])
    try:
        bid = sim.model.body_name2id(jname)
        gids = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == bid]
        best_r, best_pt = 0.0, tip
        for g in gids:
            gp = sim.data.geom_xpos[g]
            if gp[2] > anchor[2] + 0.015:
                r = float(np.linalg.norm(gp[:2] - anchor[:2]))
                if r > best_r:
                    best_r, best_pt = r, gp.copy()
        tip = best_pt
    except Exception:
        pass
    return {"joint_name": jname, "anchor": anchor, "q": q, "tip": tip}


def _microwave_info(sim, name: str) -> Optional[Dict[str, Any]]:
    """Resolve microwave_1_microjoint hinge anchor, axis, qpos, and outer door handle geom."""
    prefix = name.split("_heating")[0].split("_top")[0]
    jname = f"{prefix}_microjoint"
    try:
        jid = sim.model.joint_name2id(jname)
    except Exception:
        return None
    anchor = sim.data.xanchor[jid].copy()
    axis = sim.data.xaxis[jid].copy()
    q = float(sim.data.get_joint_qpos(jname))
    handle = anchor + np.array([0.0, -0.22, 0.0])
    try:
        bid = sim.model.body_name2id(f"{prefix}_microdoorroot")
        gids = [g for g in range(sim.model.ngeom) if sim.model.geom_bodyid[g] == bid]
        best_r, best_pt = 0.0, handle
        for g in gids:
            gp = sim.data.geom_xpos[g]
            r = float(np.linalg.norm(gp[:2] - anchor[:2]))
            if r > best_r:
                best_r, best_pt = r, gp.copy()
        handle = best_pt
        handle[2] = anchor[2]
    except Exception:
        pass
    return {"joint_name": jname, "anchor": anchor, "axis": axis, "q": q, "handle": handle}


def _parse_bddl_subgoals(env) -> List[Tuple[str, str, Optional[str]]]:
    """Extract causally ordered subgoals from official LIBERO BDDL + physical preconditions."""
    parsed = getattr(env.env, "parsed_problem", None)
    if not parsed:
        return []
    goal_state = parsed.get("goal_state", [])
    raw: List[Tuple[str, str, Optional[str]]] = []
    for pred in goal_state:
        if not isinstance(pred, (list, tuple)) or len(pred) < 2:
            continue
        op = str(pred[0]).lower()
        if op in ("on", "in") and len(pred) >= 3:
            src, dst = str(pred[1]), str(pred[2])
            raw.append((op, src, dst))
        elif op in ("open", "close", "turnon", "turnoff"):
            raw.append((op, str(pred[1]), None))

    # Causal topological ordering: open/turnon FIRST -> on/in/push SECOND -> close/turnoff LAST
    prio = {"open": 0, "turnon": 0, "on": 1, "in": 1, "push": 1, "close": 2, "turnoff": 2}
    ordered = sorted(raw, key=lambda x: prio.get(x[0], 1))

    # Physical Precondition Injection: if placing IN a closed cabinet drawer, open it FIRST!
    sim = env.env.sim
    final: List[Tuple[str, str, Optional[str]]] = []
    opened_already = {a for op, a, _ in ordered if op == "open"}
    for op, src, dst in ordered:
        if op == "in" and dst and "cabinet" in dst and dst not in opened_already:
            dinfo = _drawer_info_from_region(sim, dst)
            if dinfo is not None and dinfo["q"] > -0.08:
                final.append(("open", dst, None))
                opened_already.add(dst)
        final.append((op, src, dst))
    return final


def _quat_wxyz_yaw(q: np.ndarray) -> float:
    qw, qx, qy, qz = [float(v) for v in q]
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class LiberoPolicyController:
    """Reusable LIBERO controller with an explicit input-mode label.

    The original controller is a state-assisted benchmark controller.  It uses
    LIBERO's parsed BDDL goal and MuJoCo geometry/state to resolve subgoals and
    target poses.  Keeping that mode explicit prevents its results from being
    reported as pure-vision results.  Strict visual evaluation is rejected here
    until a separate image-based controller is wired in.
    """

    def __init__(
        self,
        env: Any,
        jepa: UniversalJEPAMPC,
        input_mode: str = "state_assisted",
    ) -> None:
        if input_mode != "state_assisted":
            raise NotImplementedError(
                "Strict visual LIBERO control is not implemented by this controller. "
                "Use the separate JEPA visual-closed-loop benchmark instead."
            )
        self.env = env
        self.jepa = jepa
        self.input_mode = input_mode
        self.privileged_state_used = input_mode == "state_assisted"
        self.subgoals = _parse_bddl_subgoals(env)
        self.sg_idx = 0
        self.phase = "approach"
        self.phase_t = 0
        self._locked_sg: int = -1
        self._locked_rim: Optional[np.ndarray] = None
        self._locked_yaw: Optional[float] = None
        self._held_off_xy: Optional[np.ndarray] = None
        self._pitch_steps: int = 0

    def reset(self) -> None:
        self.subgoals = _parse_bddl_subgoals(self.env)
        self.sg_idx = 0
        self.phase = "approach"
        self.phase_t = 0
        self._locked_sg = -1
        self._locked_rim = None
        self._locked_yaw = None
        self._held_off_xy = None
        self._pitch_steps = 0
        self.jepa.reset_episode()

    def telemetry_metadata(self) -> Dict[str, Any]:
        """Return benchmark metadata so reports cannot hide privileged inputs."""
        return {
            "controller_input_mode": self.input_mode,
            "privileged_sim_state_used": self.privileged_state_used,
            "uses_bddl_goal_state": True,
            "uses_mujoco_object_geometry": True,
        }

    def step(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Compute next 7D OSC_POSE action and rich step telemetry."""
        ee = obs["robot0_eef_pos"].copy()
        ee_quat = obs.get("robot0_eef_quat")
        grip_q = float(obs["robot0_gripper_qpos"][0]) if "robot0_gripper_qpos" in obs else 0.04
        sim = self.env.env.sim

        if self.sg_idx >= len(self.subgoals):
            return np.array([0, 0, 0, 0, 0, 0, -1.0], dtype=np.float64), {
                "phase": "done",
                "subgoal": "All BDDL subgoals completed",
                "subgoal_idx": max(0, len(self.subgoals) - 1),
                "subgoals_total": max(1, len(self.subgoals)),
                "src_pos": ee.copy(),
                "dst_pos": ee.copy(),
                "target": ee.copy(),
                "surprise": 0.0,
            }

        op, src_name, dst_name = self.subgoals[self.sg_idx]
        sg_text = f"[{self.sg_idx + 1}/{len(self.subgoals)}] {op}({src_name}{', ' + dst_name if dst_name else ''})"
        src_pos = _resolve_mujoco_pos(self.env.env, src_name)
        dst_pos = _resolve_mujoco_pos(self.env.env, dst_name) if dst_name else None
        if src_pos is None:
            src_pos = ee.copy()
        if dst_pos is None:
            dst_pos = src_pos + np.array([0.0, 0.0, 0.12])

        surprise, _ = self.jepa.observe(ee, grip_q, src_pos, dst_pos)
        self.phase_t += 1
        grip_cmd = -1.0
        target_yaw: Optional[float] = None
        drot_override: Optional[Tuple[float, float, float]] = None
        target = ee.copy()

        # ------------------------------------------------------------------
        # 1. Articulated Cabinet Drawer OPEN / CLOSE (exact MuJoCo xaxis!)
        # ------------------------------------------------------------------
        if op in ("open", "close") and "cabinet" in src_name:
            dinfo = _drawer_info_from_region(sim, src_name)
            if dinfo is not None and dinfo["handle_pos"] is not None:
                odir = dinfo["open_dir"]
                h = dinfo["handle_pos"]
                q = dinfo["q"]
                # Panda default jaws (yaw=0) open along world Y -> align jaw opening ALONG odir!
                target_yaw = math.atan2(odir[1], odir[0]) - math.pi / 2.0
                if op == "open":
                    if q < -0.140 and self.phase != "retract":
                        self.phase, self.phase_t = "retract", 0
                    if self.phase == "retract":
                        # Back cleanly away from handle along +odir AND lift UP so we never bump drawer shut!
                        target = h + odir * 0.08 + np.array([0.0, 0.0, 0.18])
                        grip_cmd = -1.0
                        if self.phase_t >= 16:
                            self.sg_idx += 1
                            self.phase, self.phase_t = "approach", 0
                    elif self.phase == "approach":
                        target = h + odir * 0.07 + np.array([0.0, 0.0, 0.07])
                        grip_cmd = -1.0
                        if np.linalg.norm(ee - target) < 0.028 or self.phase_t > 26:
                            self.phase, self.phase_t = "engage", 0
                    elif self.phase == "engage":
                        target = h - odir * 0.016 + np.array([0.0, 0.0, -0.004])
                        grip_cmd = -1.0
                        if np.linalg.norm(ee - target) < 0.020 or self.phase_t > 24:
                            self.phase, self.phase_t = "grasp", 0
                    elif self.phase == "grasp":
                        target = h - odir * 0.016 + np.array([0.0, 0.0, -0.004])
                        grip_cmd = 1.0
                        if self.phase_t >= 11:
                            self.phase, self.phase_t = "pull", 0
                    else:
                        if np.linalg.norm(ee - h) > 0.095 and self.phase_t > 10:
                            self.phase, self.phase_t = "approach", 0
                            target = h + odir * 0.07 + np.array([0.0, 0.0, 0.07])
                            grip_cmd = -1.0
                        else:
                            target = h + odir * 0.14
                            grip_cmd = 1.0
                            if self.phase_t > 55:
                                self.phase, self.phase_t = "retract", 0
                else:  # close drawer (clear cabinet top first, align close, push deeply shut!)
                    is_closed = False
                    try:
                        is_closed = bool(self.env.env._eval_predicate(["close", src_name]))
                    except Exception:
                        is_closed = q > -0.012
                    is_lower_drawer = ("bottom" in src_name) or ("middle" in src_name)
                    if is_closed or q > 0.001:
                        self.sg_idx += 1
                        self.phase, self.phase_t = "approach", 0
                        self._pitch_steps = 0
                    elif self.phase == "approach":
                        # For bottom/middle drawers, step well clear in front (+0.15 odir) and drop low BEFORE pitching!
                        app_z = 0.02 if is_lower_drawer else 0.22
                        target = h + odir * (0.15 if is_lower_drawer else 0.12) + np.array([0.0, 0.0, app_z])
                        grip_cmd = 1.0
                        if np.linalg.norm(ee - target) < 0.035 or self.phase_t > 28:
                            self.phase, self.phase_t = "align", 0
                            self._pitch_steps = 0
                    elif self.phase == "align":
                        # Descend to handle height (z=0.924) FIRST, then pitch horizontally so hand stays BELOW middle drawer (z=0.984)!
                        # Bias -0.038 X onto the left edge of the protruding handle so wrist clears upper cabinet center handles!
                        z_bias = -0.010 if is_lower_drawer else 0.0
                        side_off = np.array([-0.038, 0.0, 0.0]) if (is_lower_drawer and abs(odir[1]) > 0.5) else np.zeros(3)
                        target = h + side_off + odir * (0.11 if is_lower_drawer else 0.055) + np.array([0.0, 0.0, z_bias])
                        grip_cmd = 1.0
                        if is_lower_drawer and ee[2] < float(h[2]) + 0.025 and self._pitch_steps < 18:
                            drot_override = (-0.85 * odir[1], 0.85 * odir[0], 0.0)
                            self._pitch_steps += 1
                        if (np.linalg.norm(ee - target) < 0.028 and (not is_lower_drawer or self._pitch_steps >= 16)) or self.phase_t > 44:
                            self.phase, self.phase_t = "push", 0
                    else:
                        z_bias = -0.010 if is_lower_drawer else 0.0
                        side_off = np.array([-0.038, 0.0, 0.0]) if (is_lower_drawer and abs(odir[1]) > 0.5) else np.zeros(3)
                        target = h + side_off - odir * 0.45 + np.array([0.0, 0.0, z_bias])
                        grip_cmd = 1.0
                        if is_lower_drawer:
                            drot_override = (0.0, 0.0, 0.0)
                        if self.phase_t > 150:
                            self.sg_idx += 1
                            self.phase, self.phase_t = "approach", 0
                            self._pitch_steps = 0
            else:
                self.sg_idx += 1
                self.phase, self.phase_t = "approach", 0

        # ------------------------------------------------------------------
        # 2. Articulated Stove Rotary Knob TURNON (exact +Z rotary sweep!)
        # ------------------------------------------------------------------
        elif op in ("turnon", "turnoff") and "stove" in src_name:
            sinfo = _stove_knob_info(sim, src_name)
            if sinfo is not None:
                anc = sinfo["anchor"]
                tip = sinfo["tip"]
                q = sinfo["q"]
                rad = tip[:2] - anc[:2]
                rn = max(float(np.linalg.norm(rad)), 1e-4)
                rdir = rad / rn
                # CCW tangent (+Z rotation turns stove ON!)
                tang = np.array([-rdir[1], rdir[0]]) if op == "turnon" else np.array([rdir[1], -rdir[0]])
                stove_done = False
                try:
                    stove_done = bool(self.env.env._eval_predicate([op, src_name]))
                except Exception:
                    stove_done = (op == "turnon" and q > 1.05) or (op == "turnoff" and q < 0.15)
                if stove_done or (op == "turnon" and q > 1.15) or (op == "turnoff" and q < 0.15):
                    if self.phase != "retract":
                        self.phase, self.phase_t = "retract", 0
                    target = ee + np.array([0.0, 0.0, 0.12])
                    grip_cmd = -1.0
                    if self.phase_t >= 8:
                        self.sg_idx += 1
                        self.phase, self.phase_t = "approach", 0
                elif self.phase == "approach":
                    target = np.array([tip[0] - tang[0] * 0.035, tip[1] - tang[1] * 0.035, anc[2] + 0.09])
                    grip_cmd = 1.0
                    if np.linalg.norm(ee - target) < 0.028 or self.phase_t > 24:
                        self.phase, self.phase_t = "descend", 0
                elif self.phase == "descend":
                    target = np.array([tip[0] - tang[0] * 0.028, tip[1] - tang[1] * 0.028, anc[2] + 0.026])
                    grip_cmd = 1.0
                    if np.linalg.norm(ee - target) < 0.018 or self.phase_t > 24:
                        self.phase, self.phase_t = "rotate", 0
                else:
                    # Push lever tangentially counter-clockwise; if knob didn't turn after 30 steps, re-engage!
                    if self.phase_t == 32 and q < 0.35:
                        self.phase, self.phase_t = "approach", 0
                    target = np.array([tip[0] + tang[0] * 0.075, tip[1] + tang[1] * 0.075, anc[2] + 0.026])
                    grip_cmd = 1.0
                    if self.phase_t > 80:
                        self.sg_idx += 1
                        self.phase, self.phase_t = "approach", 0
            else:
                self.sg_idx += 1
                self.phase, self.phase_t = "approach", 0

        # ------------------------------------------------------------------
        # 3. Articulated Microwave Door CLOSE (exact hinge tangent arc!)
        # ------------------------------------------------------------------
        elif op in ("close", "open") and "microwave" in src_name:
            minfo = _microwave_info(sim, src_name)
            if minfo is not None:
                anc = minfo["anchor"]
                axis = minfo["axis"]
                h = minfo["handle"]
                q = minfo["q"]
                # Microwave door opens at q=-1.58 (pointing -Y) -> closing sweeps +X/+Y toward microwave front!
                # Check axis x (h - anc): when h-anc = [0, -0.25, 0] and axis=[0,0,1], cross = [+0.25, 0, 0] (+X!)
                sign = 1.0 if op == "close" else -1.0
                tang = sign * np.cross(axis, h - anc)
                tang[2] = 0.0
                tang = tang / max(float(np.linalg.norm(tang)), 1e-4)
                mc_done = False
                try:
                    mc_done = bool(self.env.env._eval_predicate([op, src_name]))
                except Exception:
                    mc_done = (op == "close" and q > -0.005) or (op == "open" and q < -1.2)
                if mc_done or (op == "close" and q > -0.002) or (op == "open" and q < -1.2):
                    self.sg_idx += 1
                    self.phase, self.phase_t = "approach", 0
                elif self.phase == "approach":
                    target = h - tang * 0.09 + np.array([0.0, 0.0, 0.12])
                    grip_cmd = 1.0
                    if np.linalg.norm(ee - target) < 0.035 or self.phase_t > 28:
                        self.phase, self.phase_t = "engage", 0
                elif self.phase == "engage":
                    target = h - tang * 0.065
                    grip_cmd = 1.0
                    if np.linalg.norm(ee - target) < 0.028 or self.phase_t > 26:
                        self.phase, self.phase_t = "swing", 0
                else:
                    # Push strictly tangent to door arc around hinge anchor until fully latched (q > -0.05)!
                    target = h + tang * 0.16 + np.array([0.0, 0.04 if q > -0.7 else 0.0, 0.0])
                    grip_cmd = 1.0
                    if self.phase_t > 160:
                        self.sg_idx += 1
                        self.phase, self.phase_t = "approach", 0
            else:
                self.sg_idx += 1
                self.phase, self.phase_t = "approach", 0

        # ------------------------------------------------------------------
        # 4. Non-Prehensile PUSH Skill (for wide plates > 8cm jaw!)
        # ------------------------------------------------------------------
        elif op == "push":
            bstats = _get_body_geom_stats(sim, src_name)
            p_z = float(bstats[0][2]) + 0.002 if bstats else float(src_pos[2]) + 0.002
            vec = dst_pos[:2] - src_pos[:2]
            d_og = float(np.linalg.norm(vec))
            dir_xy = vec / max(d_og, 1e-4)
            behind = np.array([src_pos[0] - dir_xy[0] * 0.095, src_pos[1] - dir_xy[1] * 0.095, p_z])
            if d_og < 0.05:
                self.sg_idx += 1
                self.phase, self.phase_t = "approach", 0
            elif self.phase == "approach":
                target = np.array([behind[0], behind[1], p_z + 0.065])
                grip_cmd = 1.0
                if np.linalg.norm(ee - target) < 0.028 or self.phase_t > 34:
                    self.phase, self.phase_t = "descend", 0
            elif self.phase == "descend":
                target = behind
                grip_cmd = 1.0
                if (np.linalg.norm(ee - behind) < 0.022 and abs(ee[2] - p_z) < 0.015) or self.phase_t > 44:
                    self.phase, self.phase_t = "push", 0
            else:
                target = np.array([src_pos[0] + dir_xy[0] * 0.09, src_pos[1] + dir_xy[1] * 0.09, p_z])
                grip_cmd = 1.0
                lat = float(np.linalg.norm((ee[:2] - src_pos[:2]) - np.dot(ee[:2] - src_pos[:2], -dir_xy) * (-dir_xy)))
                wrong_side = float(np.dot(ee[:2] - src_pos[:2], dir_xy)) > 0.025
                if (lat > 0.065 or wrong_side) and d_og > 0.06 and self.phase_t > 12:
                    self.phase, self.phase_t = "approach", 0

        # ------------------------------------------------------------------
        # 5. Geometry-Aware 6-DOF Pick-and-Place (ON / IN + Microwave Cavity!)
        # ------------------------------------------------------------------
        else:
            bstats = _get_body_geom_stats(sim, src_name)
            g_min, g_max, g_mid, bquat = bstats if bstats else (src_pos, src_pos, src_pos, np.array([1, 0, 0, 0.0]))
            obj_h = float(g_max[2] - g_min[2])

            # Clutter & Geometry-Aware 6-DOF Grasp Planner
            rim_off = np.zeros(3)
            cx, cy = float(g_mid[0]), float(g_mid[1])
            is_drawer_dst = bool(dst_name and "cabinet" in dst_name and op == "in")
            drawer_dst_info = _drawer_info_from_region(sim, dst_name) if is_drawer_dst else None
            is_microwave_dst = bool(dst_name and "microwave" in dst_name and op == "in")

            # Detect clutter along +-Y (default jaw-opening axis) from neighboring taller objects
            y_cluttered = False
            clutter_x = cx
            clutter_y = cy
            for oname, ost in getattr(self.env.env, "object_states_dict", {}).items():
                if oname == src_name or "region" in oname or "table" in oname or "plate" in oname or "cabinet" in oname or "basket" in oname:
                    continue
                try:
                    ogs = ost.get_geom_state()
                    if ogs and "pos" in ogs:
                        op3 = np.asarray(ogs["pos"], dtype=np.float64)
                        if abs(op3[0] - cx) < 0.065 and 0.035 < abs(op3[1] - cy) < 0.115 and op3[2] >= float(g_min[2]) - 0.01:
                            y_cluttered = True
                            clutter_x = float(op3[0])
                            clutter_y = float(op3[1])
                            break
                except Exception:
                    pass

            if "bowl" in src_name:
                # Compute & lock rim offset + yaw on approach/descend so transit never flips rim mid-air!
                if self._locked_sg != self.sg_idx or self.phase in ("approach", "descend"):
                    if float(g_min[2]) > 1.02 and float(g_min[2]) < 1.19 and float(g_mid[1]) < -0.05:
                        rim_off = np.array([0.046, 0.0, 0.0])
                        target_yaw = math.pi / 2.0
                    elif is_drawer_dst and drawer_dst_info is not None:
                        h_pos = drawer_dst_info["handle_pos"]
                        # If bowl sits adjacent to an open overhanging upper drawer, grasp the far X rim AWAY from drawer!
                        if h_pos is not None and drawer_dst_info["q"] < -0.06 and abs(cy - float(h_pos[1])) < 0.12 and abs(cx - float(h_pos[0])) > 0.05 and float(h_pos[2]) > float(g_max[2]) + 0.02:
                            side_x = -0.046 if cx < float(h_pos[0]) else 0.046
                            rim_off = np.array([side_x, 0.0, 0.0])
                            target_yaw = math.pi / 2.0
                        else:
                            od = drawer_dst_info["open_dir"]
                            rim_off = np.array([od[0] * 0.046, od[1] * 0.046, 0.0])
                            target_yaw = None
                    else:
                        rim_off = np.array([0.0, 0.047, 0.0])
                        target_yaw = None
                    self._locked_sg = self.sg_idx
                    self._locked_rim = rim_off.copy()
                    self._locked_yaw = target_yaw
                else:
                    rim_off = self._locked_rim if self._locked_rim is not None else np.array([0.0, 0.047, 0.0])
                    target_yaw = self._locked_yaw
                grasp_z = float(g_max[2]) - 0.010 if obj_h > 0.01 else float(src_pos[2]) + 0.024
            elif "plate" in src_name:
                # Rim-grasp curved plate lip cleanly along +Y (4.6cm radius)
                rim_off = np.array([0.0, 0.046, 0.0])
                grasp_z = float(g_max[2]) + 0.002 if obj_h > 0.002 else float(src_pos[2]) + 0.006
            elif "mug" in src_name:
                # For microwave insertion (+Y), grasp the -Y rim so the mug projects +4cm IN FRONT of fingers!
                rim_off = np.array([0.0, -0.036 if is_microwave_dst else 0.036, 0.0])
                grasp_z = float(g_max[2]) - 0.018 if obj_h > 0.02 else float(src_pos[2]) + 0.048
            elif "book" in src_name:
                grasp_z = float(g_mid[2])
                target_yaw = _quat_wxyz_yaw(bquat) + math.pi / 2.0
            elif any(k in src_name for k in ("cream_cheese", "butter", "pudding")):
                grasp_z = float(g_mid[2]) + 0.002
                # On low living-room tables (z<0.50), Panda's vertical-wrist reach envelope ends near r~0.60m (x~0.075).
                # Grasp the INWARD (-X) end of an elongated box (within its body bounds) so Panda reaches z=0.445 cleanly!
                if float(g_mid[2]) < 0.50 and float(np.hypot(cx + 0.51, cy)) > 0.58:
                    cx = max(float(g_min[0]) + 0.005, min(cx, 0.064))
                    if y_cluttered:
                        # Bias slightly away from tall Y-neighbor (e.g. milk carton) so upper finger never grazes it!
                        cy = cy + (-0.006 if clutter_y > cy else 0.006)
                elif y_cluttered:
                    shift = 0.024 if cx >= clutter_x else -0.024
                    cx = float(np.clip(cx + shift, float(g_min[0]) + 0.010, float(g_max[0]) - 0.010))
            elif "moka" in src_name:
                # Moka pot handle extends 12.5cm along Y; narrow cylindrical body is 6.0cm along X -> rotate jaws 90deg!
                cy = float(g_max[1]) - 0.038
                grasp_z = float(g_min[2]) + 0.042
                target_yaw = math.pi / 2.0
            elif "wine_bottle" in src_name:
                grasp_z = float(g_min[2]) + 0.075
            elif any(k in src_name for k in ("bottle", "ketchup", "sauce", "milk", "juice", "soup")):
                grasp_z = float(g_mid[2]) + 0.010 if obj_h > 0.02 else float(src_pos[2]) + 0.035
            else:
                grasp_z = float(g_mid[2]) + 0.006 if obj_h > 0.01 else float(src_pos[2]) + 0.012

            grasp_pt = np.array([cx + rim_off[0], cy + rim_off[1], grasp_z])
            # Use closed-loop measured held offset during transit/place/release for millimeter placement precision!
            eff_off_xy = self._held_off_xy if (self._held_off_xy is not None and self.phase in ("transit", "place", "release")) else rim_off[:2]
            place_xy = dst_pos[:2] + eff_off_xy
            # For two moka pots on one stove burner, offset pot 1 & pot 2 cleanly so they don't collide!
            if "moka_pot_1" in src_name and dst_name and "stove" in dst_name and len(self.subgoals) >= 3:
                place_xy = place_xy + np.array([-0.04, 0.0])
            elif "moka_pot_2" in src_name and dst_name and "stove" in dst_name:
                place_xy = place_xy + np.array([0.04, 0.0])
            # For bottom/middle cabinet drawers partially tucked under upper drawers, target centered exposed pocket!
            if is_drawer_dst and drawer_dst_info is not None and ("bottom" in dst_name or "middle" in dst_name):
                od = drawer_dst_info["open_dir"]
                place_xy = dst_pos[:2] + od[:2] * 0.026 + eff_off_xy

            # Safe lift clearance clamped inside Panda workspace ceiling (1.34m)
            lift_z = min(1.34, max(float(g_max[2]) + 0.16, float(dst_pos[2]) + (0.20 if is_drawer_dst else 0.16)))

            if self.phase == "approach":
                self._held_off_xy = None
                self._pitch_steps = 0
                is_low_clutter = bool(y_cluttered and float(g_mid[2]) < 0.50)
                target = grasp_pt + np.array([0.0, 0.0, 0.19 if is_low_clutter else 0.13])
                grip_cmd = -1.0
                if not is_drawer_dst:
                    arrived = (np.linalg.norm(ee[:2] - target[:2]) < 0.018 and abs(ee[2] - target[2]) < 0.028) or self.phase_t > 34
                else:
                    arrived = np.linalg.norm(ee - target) < 0.028 or self.phase_t > 28
                if arrived:
                    self.phase, self.phase_t = "descend", 0
            elif self.phase == "descend":
                target = grasp_pt
                grip_cmd = -1.0
                if np.linalg.norm(ee - target) < 0.018 or self.phase_t > 28:
                    self.phase, self.phase_t = "grasp", 0
            elif self.phase == "grasp":
                target = grasp_pt
                grip_cmd = 1.0
                if self.phase_t >= 11:
                    self.phase, self.phase_t = "lift", 0
            elif self.phase == "lift":
                target = np.array([grasp_pt[0], grasp_pt[1], lift_z])
                grip_cmd = 1.0
                if self.phase_t >= 12 and np.linalg.norm(ee[:2] - grasp_pt[:2]) > 0.095:
                    self.phase, self.phase_t = "approach", 0
                elif ee[2] >= lift_z - 0.035 or self.phase_t > 26:
                    # Measure exact physical XY offset between EE and lifted object center for zero-drift placement!
                    meas = ee[:2] - g_mid[:2]
                    if float(np.linalg.norm(meas)) < 0.075:
                        self._held_off_xy = np.clip(meas, -0.06, 0.06)
                    self.phase, self.phase_t = ("pre_insert" if is_microwave_dst else "transit"), 0
            elif self.phase == "pre_insert":
                # Microwave cavity center X is ~0.04m left of heating_region site; stay HIGH (z=dst+0.032) so mug clears 4.4cm floor step!
                cav_x = float(dst_pos[0]) - 0.038
                target = np.array([cav_x, float(dst_pos[1]) - 0.25, float(dst_pos[2]) + 0.032])
                grip_cmd = 1.0
                if np.linalg.norm(ee - target) < 0.028 or self.phase_t > 32:
                    self.phase, self.phase_t = "insert", 0
                    self._pitch_steps = 0
            elif self.phase == "insert":
                # Gently tilt +40deg (10 steps) while carrying mug past the y=0.269 floor step (ee_y~0.215 -> mug_y~0.285 ON microwave floor!)
                cav_x = float(dst_pos[0]) - 0.038
                target = np.array([cav_x, float(dst_pos[1]) - 0.140, float(dst_pos[2]) + 0.015])
                grip_cmd = 1.0
                if self._pitch_steps < 10:
                    drot_override = (0.60, 0.0, 0.0)
                    self._pitch_steps += 1
                else:
                    drot_override = (0.0, 0.0, 0.0)
                if ee[1] > float(dst_pos[1]) - 0.165 or self.phase_t > 28:
                    self.phase, self.phase_t = "release_lip", 0
            elif self.phase == "release_lip":
                # FIRST hold stationary for 10 steps while jaws fully open so mug settles ON microwave floor (never dragged back!),
                # THEN pull straight back -Y out of doorway before horizontal fingertip push!
                cav_x = float(dst_pos[0]) - 0.038
                if self.phase_t <= 10:
                    target = np.array([cav_x, float(dst_pos[1]) - 0.145, float(dst_pos[2]) + 0.012])
                else:
                    target = np.array([cav_x, float(dst_pos[1]) - 0.25, float(dst_pos[2]) - 0.015])
                grip_cmd = -1.0
                drot_override = (0.0, 0.0, 0.0)
                if (self.phase_t > 18 and np.linalg.norm(ee - target) < 0.028) or self.phase_t > 32:
                    self.phase, self.phase_t = "pitch_fwd", 0
            elif self.phase == "pitch_fwd":
                # Finish pitching wrist +90deg around X so fingertips point horizontally +Y while wrist stays below roof!
                cav_x = float(dst_pos[0]) - 0.038
                target = np.array([cav_x, float(dst_pos[1]) - 0.23, float(dst_pos[2]) - 0.020])
                grip_cmd = 1.0
                if self._pitch_steps < 20:
                    drot_override = (0.85, 0.0, 0.0)
                    self._pitch_steps += 1
                else:
                    self.phase, self.phase_t = "push_in", 0
            elif self.phase == "push_in":
                # Slide upright mug smoothly along the flat microwave floor DEEP into heating_region (mug_y -> 0.37)!
                cav_x = float(dst_pos[0]) - 0.038
                target = np.array([cav_x, float(dst_pos[1]) + 0.055, float(dst_pos[2]) - 0.025])
                grip_cmd = 1.0
                drot_override = (0.0, 0.0, 0.0)
                if (ee[1] > float(dst_pos[1]) - 0.020) or self.phase_t > 58:
                    self.phase, self.phase_t = "release_horiz", 0
            elif self.phase == "release_horiz":
                # Open jaws slightly + retract cleanly along -Y without hooking the mug handle, then unpitch back to vertical!
                cav_x = float(dst_pos[0]) - 0.038
                target = np.array([cav_x, float(dst_pos[1]) - 0.29, float(dst_pos[2]) + 0.025])
                grip_cmd = -1.0
                if self.phase_t > 14 and self._pitch_steps > 0:
                    drot_override = (-0.85, 0.0, 0.0)
                    self._pitch_steps -= 1
                if self.phase_t >= 40:
                    self.sg_idx += 1
                    self.phase, self.phase_t = "approach", 0
                    self._pitch_steps = 0
            elif self.phase == "transit":
                if self.phase_t >= 6 and np.linalg.norm(ee[:2] - grasp_pt[:2]) > 0.11:
                    self.phase, self.phase_t = "approach", 0
                    target = grasp_pt + np.array([0.0, 0.0, 0.13])
                    grip_cmd = -1.0
                else:
                    carry_z = min(1.34, max(float(dst_pos[2]) + (0.20 if is_drawer_dst else 0.16), float(ee[2])))
                    target = np.array([place_xy[0], place_xy[1], carry_z])
                    grip_cmd = 1.0
                    if np.linalg.norm(ee[:2] - place_xy) < 0.026 or self.phase_t > 38:
                        self.phase, self.phase_t = "place", 0
            elif self.phase == "place":
                is_lower_dst = bool(is_drawer_dst and dst_name and ("bottom" in dst_name or "middle" in dst_name))
                extra_z = 0.030 if is_lower_dst else (0.048 if is_drawer_dst else (0.075 if op == "in" else (0.105 if "wine_bottle" in src_name else (0.068 if "moka" in src_name else 0.052))))
                if dst_name and "caddy" in dst_name:
                    extra_z = 0.085
                target = np.array([place_xy[0], place_xy[1], float(dst_pos[2]) + extra_z])
                grip_cmd = 1.0
                if np.linalg.norm(ee - target) < 0.024 or self.phase_t > 44:
                    self.phase, self.phase_t = "release", 0
            else:
                target = np.array([place_xy[0], place_xy[1], min(1.34, float(dst_pos[2]) + 0.17)])
                grip_cmd = -1.0
                if self.phase_t >= 12:
                    self.sg_idx += 1
                    self.phase, self.phase_t = "approach", 0
                    self._held_off_xy = None

        a6 = self.jepa.plan_se3_action(
            ee, target, grip_cmd, src_pos, dst_pos, gain=1.65,
            ee_quat_xyzw=ee_quat, target_yaw=target_yaw, drot_override=drot_override,
        )
        action = np.array([a6[0], a6[1], a6[2], a6[3], a6[4], a6[5], grip_cmd], dtype=np.float64)
        return action, {
            "phase": self.phase,
            "subgoal": sg_text,
            "subgoal_idx": min(self.sg_idx, max(0, len(self.subgoals) - 1)),
            "subgoals_total": max(1, len(self.subgoals)),
            "src_pos": src_pos,
            "dst_pos": dst_pos,
            "target": target,
            "surprise": surprise,
        }


class StrictVisualLiberoPolicyController:
    """Strict LIBERO controller using only RGB, proprioception and language.

    No BDDL goal state, object names, MuJoCo body/site coordinates, joint
    positions, or task ids are passed to the policy. The task language is the
    only task-level conditioning. The trained Kinesis-JEPA v2 actor predicts a
    short action chunk directly from the two rendered camera images and the
    allowed 9-D robot proprioception vector.
    """

    def __init__(self, model: Any, visual_encoder: Any, text_encoder: Any, language: str, device: Any) -> None:
        import torch

        self.model = model
        self.visual_encoder = visual_encoder
        self.device = device
        self.text_embedding = torch.from_numpy(text_encoder.encode_texts([language])).to(device)
        # Constant zero is used for compatibility with the checkpoint's task
        # embedding. It carries no LIBERO task identity.
        self.task_ids = torch.zeros(1, dtype=torch.long, device=device)
        self.action_buffer: List[np.ndarray] = []
        self.last_surprise = 0.0

    def reset(self) -> None:
        self.action_buffer.clear()
        if hasattr(self.model, "reset_coasting"):
            self.model.reset_coasting()

    def telemetry_metadata(self) -> Dict[str, Any]:
        return {
            "controller_input_mode": "strict_visual_proprio",
            "privileged_sim_state_used": False,
            "uses_bddl_goal_state": False,
            "uses_mujoco_object_geometry": False,
            "uses_task_id": False,
        }

    def step(self, obs: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        import torch
        from jepa_lab.dataset import extract_proprio9

        if not self.action_buffer:
            exo = np.asarray(obs["agentview_image"])[::-1].copy()
            wrist = np.asarray(obs["robot0_eye_in_hand_image"])[::-1].copy()
            vis = torch.from_numpy(self.visual_encoder.encode_dual_single(exo, wrist)).unsqueeze(0).to(self.device)
            proprio = torch.from_numpy(extract_proprio9(obs)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                a_norm = self.model.predict_action_chunk(
                    vis, proprio, self.text_embedding, self.task_ids,
                    use_latent_coasting=True,
                )
                actions = self.model.denorm_action(a_norm)[0].detach().cpu().numpy()
            self.action_buffer = [np.clip(a, -1.0, 1.0).astype(np.float64) for a in actions]

        action = self.action_buffer.pop(0)
        return action, {
            "phase": "visual_policy",
            "subgoal": "language-conditioned visual policy",
            "subgoal_idx": 0,
            "subgoals_total": 1,
            "src_pos": np.zeros(3, dtype=np.float64),
            "dst_pos": np.zeros(3, dtype=np.float64),
            "target": np.zeros(3, dtype=np.float64),
            "surprise": float(self.last_surprise),
        }


def _eval_single_libero_task(
    suite_name: str,
    task_id: int,
    task,
    init_states,
    episodes: int = 1,
    model_hub: Any = None,
    save_dir: Optional[Path] = None,
    visual_policy_factory: Any = None,
) -> Dict[str, Any]:
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=128,
        camera_widths=128,
    )
    env.seed(0)

    jepa = UniversalJEPAMPC(action_scale=0.05, cem_samples=32, cem_elites=6, cem_iters=2, horizon=4)
    if visual_policy_factory is None:
        raise RuntimeError(
            "Strict visual LIBERO evaluation requires a trained visual policy. "
            "The legacy state-assisted controller is intentionally disabled in the official runner."
        )
    ctrl = visual_policy_factory(task.language)
    successes = 0
    dino_latencies = []
    t0 = time.perf_counter()
    n_eps = min(episodes, len(init_states))

    for ep in range(n_eps):
        env.reset()
        obs = env.set_init_state(init_states[ep])
        ctrl.reset()

        if save_dir is not None and task_id == 0 and ep == 0 and "agentview_image" in obs:
            from PIL import Image
            save_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(obs["agentview_image"][::-1]).save(save_dir / f"libero_{suite_name}_exo.png")
            if "robot0_eye_in_hand_image" in obs:
                Image.fromarray(obs["robot0_eye_in_hand_image"][::-1]).save(save_dir / f"libero_{suite_name}_wrist.png")

        ep_ok = False
        max_steps = 460 if suite_name == "libero_10" else (360 if suite_name == "libero_goal" else 220)

        for step in range(max_steps):
            if model_hub is not None and task_id == 0 and step == 20 and "agentview_image" in obs:
                r = model_hub.encode_vision_jepa(f"libero_{suite_name}", obs["agentview_image"][::-1], [0, 0, 0, 0])
                if r:
                    dino_latencies.append(r["inference_ms"])

            action, _ = ctrl.step(obs)
            obs, _, done, _ = env.step(action)
            if env.check_success():
                ep_ok = True
                break
            if done:
                break

        if ep_ok:
            successes += 1

    env.close()
    return {
        "suite": suite_name,
        "task_id": task_id,
        "name": task.name,
        "language": task.language,
        "subgoals": None,
        "episodes": n_eps,
        "successes": successes,
        "success_rate_pct": round(100.0 * successes / max(1, n_eps), 1),
        "jepa_mean_plan_ms": round(jepa.telemetry.mean_plan_ms, 2),
        "dinov2_mps_ms": round(statistics.mean(dino_latencies), 1) if dino_latencies else 0.0,
        **ctrl.telemetry_metadata(),
        "wall_s": round(time.perf_counter() - t0, 1),
    }


def run_libero_suite(
    suites: Tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10"),
    episodes_per_task: int = 1,
    model_hub: Any = None,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    cfg_dir = Path.home() / ".libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = cfg_dir / "config.yaml"
    libero_pkg = LIBERO_REPO / "libero" / "libero"
    if not cfg_file.exists():
        cfg_file.write_text(
            f"benchmark_root: {libero_pkg}\n"
            f"bddl_files: {libero_pkg / 'bddl_files'}\n"
            f"init_states: {libero_pkg / 'init_files'}\n"
            f"datasets: {ROOT / 'third_party' / 'libero_datasets'}\n"
            f"assets: {libero_pkg / 'assets'}\n",
            encoding="utf-8",
        )

    from libero.libero import benchmark, get_libero_path
    import torch
    from jepa_lab.dataset import FrozenDINOv2SpatialEncoder, FrozenGroundedTextEncoder, get_device
    from jepa_lab.models import KinesisJEPAv2

    # The official LIBERO runner is strict by construction. Fail loudly when
    # the trained visual policy or its local visual encoders are unavailable,
    # instead of silently falling back to the old state-assisted controller.
    ckpt_path = ROOT / "jepa_lab" / "checkpoints" / "kinesis_jepa_v2.pt"
    if not ckpt_path.is_file():
        raise RuntimeError(f"Missing strict visual policy checkpoint: {ckpt_path}")
    device = get_device()
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    visual_model = KinesisJEPAv2(blob["stats"], num_tasks=16)
    visual_model.load_state_dict(blob["state_dict"], strict=True)
    visual_model = visual_model.to(device).eval()
    visual_encoder = FrozenDINOv2SpatialEncoder(device=device)
    text_encoder = FrozenGroundedTextEncoder()

    def visual_policy_factory(language: str) -> StrictVisualLiberoPolicyController:
        return StrictVisualLiberoPolicyController(
            visual_model, visual_encoder, text_encoder, language, device
        )

    print(f"\n=== [Official Benchmark 4/4] Official LIBERO ({len(suites)} Suites · 40 BDDL Franka Panda Tasks) ===")
    bench_dict = benchmark.get_benchmark_dict()
    suite_summaries: Dict[str, Any] = {}
    all_tasks: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for sname in suites:
        task_suite = bench_dict[sname]()
        n_tasks = task_suite.n_tasks
        s_results = []
        for tid in range(n_tasks):
            task = task_suite.get_task(tid)
            init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
            init_states = torch.load(init_path, weights_only=False)
            try:
                res = _eval_single_libero_task(
                    sname, tid, task, init_states,
                    episodes=episodes_per_task, model_hub=model_hub, save_dir=save_dir,
                    visual_policy_factory=visual_policy_factory,
                )
            except Exception as exc:
                res = {
                    "suite": sname,
                    "task_id": tid,
                    "name": task.name,
                    "language": task.language,
                    "error": str(exc)[:180],
                    "success_rate_pct": 0.0,
                }
            s_results.append(res)
            all_tasks.append(res)
            status = "PASS" if res.get("success_rate_pct", 0) > 0 else ("ERR" if "error" in res else "FAIL")
            print(f"  [{sname} {tid+1:02d}/{n_tasks}] {status} | {task.language[:55]}")

        sr = round(statistics.mean(r["success_rate_pct"] for r in s_results), 1)
        suite_summaries[sname] = {
            "n_tasks": n_tasks,
            "success_rate_pct": sr,
            "solved_tasks": sum(1 for r in s_results if r.get("success_rate_pct", 0) > 0),
        }
        print(f"  >>> {sname} Suite SR = {sr}% ({suite_summaries[sname]['solved_tasks']}/{n_tasks})")

    overall_sr = round(statistics.mean(r["success_rate_pct"] for r in all_tasks), 1) if all_tasks else 0.0
    return {
        "benchmark": "Official LIBERO (4 Suites · 40 BDDL Tasks · strict visual+proprio controller)",
        "total_tasks": len(all_tasks),
        "episodes_per_task": episodes_per_task,
        "overall_success_rate_pct": overall_sr,
        "by_suite": suite_summaries,
        "wall_s": round(time.perf_counter() - t_all, 1),
        "tasks": all_tasks,
    }
