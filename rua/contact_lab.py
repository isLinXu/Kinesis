"""Optional MuJoCo tabletop workcell. No connection to a device or live task queue."""
import math

import mujoco as mj
import numpy as np

from .rgbd import locate

K = np.array([[320., 0, 80], [0, 320., 60], [0, 0, 1.]])
CAM = np.diag([1., -1., -1., 1.])
CAM[2, 3] = .42
TARGET = np.array([.052, .018])
DT = .001


def workcell(seed, reverse=False):
    rng = np.random.default_rng(seed)
    large = seed % 2
    length, width = (.078, .046) if large else (.052, .028)
    mass = rng.uniform(.14, .20) if bool(large) != reverse else rng.uniform(.035, .055)
    friction = rng.uniform(.38, .72)
    yaw = rng.uniform(-1.4, 1.4)
    x, y = rng.uniform(-.045, -.015), rng.uniform(-.019, .019)
    fingers = "".join(f"""
        <body name="{name}" pos="0 {sign*.045} 0" gravcomp="1">
          <joint name="{name}" type="slide" axis="0 {-sign} 0" range="0 .04" damping="5"/>
          <geom type="box" size=".016 .004 .015" mass=".035"/>
        </body>""" for name, sign in (("left", 1), ("right", -1)))
    xml = f"""<mujoco>
      <compiler angle="radian"/>
      <option timestep="{DT}" integrator="implicitfast" cone="elliptic" iterations="60" impratio="5"/>
      <default><geom friction="{friction} .001 .0001" solref=".004 1" condim="4"/></default>
      <worldbody>
        <geom name="table" type="plane" size=".3 .3 .01" rgba=".55 .55 .55 1"/>
        <body name="block" pos="{x} {y} .021" euler="0 0 {yaw}">
          <freejoint/><geom name="blue" type="box" size="{length/2} {width/2} .02"
             mass="{mass}" rgba=".08 .32 .93 1"/>
        </body>
        <body name="hand" pos="0 0 .135" gravcomp="1">
          <inertial pos="0 0 0" mass=".32" diaginertia=".001 .001 .001"/>
          <joint name="x" type="slide" axis="1 0 0"/>
          <joint name="y" type="slide" axis="0 1 0"/>
          <joint name="z" type="slide" axis="0 0 1"/>
          <joint name="yaw" type="hinge" axis="0 0 1"/>
          {fingers}
        </body>
      </worldbody>
      <actuator>
        <position joint="x" kp="4200" kv="82"/>
        <position joint="y" kp="4200" kv="82"/>
        <position joint="z" kp="4200" kv="82"/>
        <position joint="yaw" kp="18" kv=".32"/>
        <motor joint="left"/><motor joint="right"/>
      </actuator>
    </mujoco>"""
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    d.joint("x").qpos[0] = d.ctrl[0] = -.16
    mj.mj_step(m, d, nstep=150)
    return m, d, dict(mass_kg=mass, friction=friction, yaw_rad=yaw)


def render(m, d, seed):
    """Pinhole ray casting. Geom IDs are used only for shading, never passed to locate."""
    v, u = np.indices((120, 160))
    rays = np.stack([(u-80)/320, (60-v)/320, -np.ones_like(u)], -1).reshape(-1, 3)
    norms = np.linalg.norm(rays, axis=1)
    ids = np.empty(u.size, np.int32)
    distance = np.empty(u.size)
    mj.mj_multiRay(m, d, CAM[:3, 3].copy(), (rays/norms[:, None]).ravel(), None, 1,
                   -1, ids, distance, u.size, 1.)
    bgr = m.geom_rgba[ids, 2::-1]*255
    bgr[ids < 0] = 0
    rng = np.random.default_rng(seed+100000)
    bgr = np.clip(bgr + rng.normal(0, 5, bgr.shape), 0, 255).astype(np.uint8)
    z = distance/norms + rng.normal(0, .00035, u.size)
    z[rng.random(u.size) < .035] = 0
    return bgr.reshape(120, 160, 3), z.reshape(u.shape)


def run(seed, policy, *, delay_ms=40, hide=False, reverse=False, recover=False):
    m, d, scene = workcell(seed, reverse)
    bgr, z = render(m, d, seed)
    if hide:
        bgr[:] = 0
    if type(delay_ms) is not int or not 0 <= delay_ms <= 500:
        raise ValueError("Invalid latency")
    if delay_ms:
        mj.mj_step(m, d, nstep=delay_ms)
    obs = locate(bgr, z, K, delay_ms/1000)
    result = dict(seed=seed, scene=scene, observation=obs, trace=[], success=False,
                  source="mujoco", motion_authorized=False)
    if obs["status"] != "observed":
        return dict(result, reason=obs["status"])
    face = CAM @ obs["camera_from_face"]
    x, y, top = face[:3, 3]
    yaw = math.atan2(face[1, 0], face[0, 0])
    if abs(top-.04) > .003 or face[2, 2] < .98:
        return dict(result, reason="pose_rejected")
    # The policy has no access to seed, mass, friction or simulator state.
    force = float(policy(obs["size_m"][1]))
    if not .2 <= force <= 5:
        raise ValueError("Invalid simulation effort")
    initial = d.body("block").xpos.copy()
    result.update(force_n=force, xy_error_mm=1000*math.dist([x,y], initial[:2]),
                  yaw_error_deg=math.degrees(abs(math.remainder(yaw-scene["yaw_rad"], math.pi))))
    stats = dict(peak_n=0., bilateral_ms=0, high_m=0., table_collision=False)
    wrench = np.zeros(6)
    blue = m.geom("blue").id
    table = m.geom("table").id

    def move(stage, xy, height, effort, steps):
        start = d.ctrl.copy()
        end = np.array([*xy, height-.135, yaw, effort, effort])
        for i in range(1, steps+1):
            t = i/steps
            d.ctrl[:] = start + (end-start)*(t*t*(3-2*t))
            mj.mj_step(m, d)
            touched = set()
            normal = 0.
            for j, c in enumerate(d.contact):
                a, b = c.geom
                if table in (a,b):
                    if blue not in (a,b):
                        stats["table_collision"] = True
                elif blue in (a,b):
                    mj.mj_contactForce(m, d, j, wrench)
                    normal += wrench[0]
                    if wrench[0] > .005:
                        touched.add(b if a == blue else a)
            p = d.body("block").xpos
            stats["peak_n"] = max(stats["peak_n"], normal)
            stats["high_m"] = max(stats["high_m"], float(p[2]))
            stats["bilateral_ms"] += int(len(touched) == 2)
            if i % 20 == 0:
                result["trace"].append(dict(stage=stage, t=round(d.time, 3), normal_n=round(normal, 4),
                    block=p.round(5).tolist(), hand=d.body("hand").xpos.round(5).tolist()))

    move("approach", [x,y], .135, 0., 380)
    move("lower", [x,y], top-.018, 0., 400)
    move("close", [x,y], top-.018, force, 240)
    move("lift", [x,y], .115, force, 400)
    # Use contact persistence to decide whether to transport. Object pose is for scoring.
    lifted = all(r["normal_n"] > .05 for r in result["trace"][-3:])
    result["retries"] = 0
    if recover and not lifted and stats["bilateral_ms"] and not stats["table_collision"]:
        retry = policy.after_slip(force)
        if retry is not None and force < retry <= 5:
            move("open", [x,y], .115, -1., 200)
            move("park", [-.16, 0.], .135, 0., 450)
            bgr, z = render(m, d, seed+50000)
            if delay_ms:
                mj.mj_step(m, d, nstep=delay_ms)
            fresh = locate(bgr, z, K, delay_ms/1000)
            result["retry_observation"] = fresh
            if fresh["status"] == "observed":
                again = CAM @ fresh["camera_from_face"]
                nx, ny, nz = again[:3, 3]
                if (abs(nz-.04) <= .003 and again[2, 2] >= .98 and math.hypot(nx-x, ny-y) < .02
                        and abs(fresh["size_m"][1]-obs["size_m"][1]) < .003):
                    result.update(retries=1, retry_force_n=retry)
                    yaw = math.atan2(again[1, 0], again[0, 0])
                    x, y, top = nx, ny, nz
                    force = retry
                    move("retry_approach", [x,y], .135, 0., 420)
                    move("retry_lower", [x,y], top-.018, 0., 400)
                    move("retry_close", [x,y], top-.018, force, 240)
                    move("retry_lift", [x,y], .115, force, 400)
                    lifted = all(r["normal_n"] > .05 for r in result["trace"][-3:])
    if lifted:
        move("carry", TARGET, .115, force, 500)
        move("place", TARGET, .024, force, 420)
    move("release", TARGET if lifted else [x,y], .024 if lifted else .115, -1., 200)
    move("retract", TARGET if lifted else [x,y], .135, 0., 380)
    move("settle", TARGET if lifted else [x,y], .135, 0., 240)
    stable = all(math.dist(row["block"], [*TARGET, .02]) < .008 for row in result["trace"][-10:])
    if stats["table_collision"]:
        reason = "table_collision"
    elif not lifted:
        reason = "slip" if stats["bilateral_ms"] else "miss"
    elif not stable or np.linalg.norm(d.qvel[:3]) > .01:
        reason = "dropped"
    else:
        reason = "placed"
    return dict(result, **stats, reason=reason, success=reason == "placed")
