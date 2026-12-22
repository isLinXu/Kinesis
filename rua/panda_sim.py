"""Studio Panda with MuJoCo joint dynamics. No device drivers."""
from functools import lru_cache
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .embodiment import ActionCommand, SimTabletopAdapter

ASSETS = Path(__file__).resolve().parents[1]/"web/assets/franka"


def numbers(values):
    return " ".join(str(float(x)) for x in values)


@lru_cache(maxsize=1)
def panda_xml():
    # Studio distributes the visual vertices in a single binary, without the XML's STL files.
    from scipy.spatial import ConvexHull
    root = ET.parse(ASSETS/"panda.xml").getroot()
    root.remove(root.find("keyframe"))
    root.find("option").attrib.update(timestep=".002", cone="elliptic", impratio="8")
    asset = root.find("asset")
    asset.clear()
    bodies = json.loads((ASSETS/"franka_manifest.json").read_text())["bodies"]
    raw = (ASSETS/"franka_panda.bin").read_bytes()
    for body in root.iter("body"):
        name = body.get("name")
        body.set("gravcomp", "1")
        for geom in body.findall("geom"):
            body.remove(geom)
        if name.endswith("_finger"):
            ET.SubElement(body, "geom", name=name, type="box", size=".011 .004 .017",
                          pos="0 .004 .04", friction="1.6 .007 .001", condim="4", solref=".006 1")
            continue
        vertices = np.vstack([np.frombuffer(raw, "<f4", count=3*g["vertex_count"],
                              offset=g["pos_offset"]).reshape(-1,3) for g in bodies[name]])
        hull = ConvexHull(vertices)
        ET.SubElement(asset, "mesh", name=name, vertex=numbers(vertices[hull.vertices].round(6).ravel()))
        ET.SubElement(body, "geom", type="mesh", mesh=name, group="3")
    root.find("worldbody/body").attrib.update(pos="0 -.44 0", quat="1 0 0 1")
    ET.SubElement(root.find(".//body[@name='hand']"), "site", name="tcp", pos="0 0 .1034")
    for act in root.find("actuator"):
        if act.get("name") != "actuator8":
            gain = float(act.get("gainprm"))
            act.set("biasprm", f"0 {-gain} {-gain*.035}")
        else:
            act.attrib.update(gainprm=str(700*.04/255), biasprm="0 -700 -12")
    return ET.tostring(root)


def model(objects):
    root = ET.fromstring(panda_xml())
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="table", type="box", pos="0 0 -.025", size=".55 .34 .025")
    obstacle = ET.SubElement(world, "body", mocap="true", name="obstacle", pos="0 0 -2")
    ET.SubElement(obstacle, "geom", name="obstacle", type="sphere", size=".075")
    for oid, obj in objects.items():
        body = ET.SubElement(world, "body", name=oid, pos=numbers(obj.pos))
        ET.SubElement(body, "freejoint", name=oid)
        kind = {"cube":"box", "sphere":"sphere"}.get(obj.shape, "cylinder")
        r = min(.036, obj.radius)
        size = {"box":[r,r,obj.height/2], "sphere":[r], "cylinder":[r,obj.height/2]}[kind]
        if obj.shape=="bar":
            kind,size = "box",[r,.047,obj.height/2]
            body.set("quat",numbers([math.cos(obj.yaw/2),0,0,math.sin(obj.yaw/2)]))
            if hasattr(obj,"support"):
                body.set("quat",numbers(obj.support["quat"]))
                ET.SubElement(world,"geom",name="pad_"+oid,type="box",pos=numbers(obj.support["pos"]),
                              size=".047 .061 .015",quat=numbers(obj.support["quat"]),rgba=".34 .36 .4 1")
        if obj.shape=="beam":
            kind,size = "box",[r,.065,obj.height/2]
        color = [v/255 for v in bytes.fromhex(obj.hex_color[1:])]
        spec = dict(type=kind, size=numbers(size))
        if hasattr(obj,"volumes"):
            volume = sum(w*h*d for x,y,z,w,h,d in obj.volumes)
            for i,(x,y,z,w,h,d) in enumerate(obj.volumes):
                ET.SubElement(body,"geom",name=oid if not i else f"{oid}_part{i}",type="box",
                              size=numbers([w/2,h/2,d/2]),pos=numbers([x,y,z]),
                              mass=str(obj.mass*w*h*d/volume),solref=".006 1",rgba=numbers([*color,1]))
            continue
        if hasattr(obj,"pieces"):
            area = sum(w*h for x,y,w,h in obj.pieces)
            for i,(x,y,w,h) in enumerate(obj.pieces):
                ET.SubElement(body,"geom",name=oid if not i else f"{oid}_part{i}",type="box",
                              size=numbers([w/2,h/2,obj.height/2]),pos=numbers([x,y,0]),
                              mass=str(obj.mass*w*h/area),solref=".006 1",rgba=numbers([*color,1]))
            continue
        if hasattr(obj,"outline"):
            # An inset flat base gives the mesh a distributed support contact.
            ET.SubElement(body,"geom",name=oid+"_foot",type="box",mass="0",
                          size=numbers([r*.65,r*.65,.002]),pos=numbers([0,0,.002-obj.height/2]),
                          rgba=numbers([*color,1]))
            verts = [v for z in (.004-obj.height/2,obj.height/2) for x,y in obj.outline for v in (x,y,z)]
            ET.SubElement(root.find("asset"),"mesh",name=oid,vertex=numbers(verts))
            spec = dict(type="mesh",mesh=oid)
        if kind == "cylinder":
            # A planar inset foot gives the vessel four stable support contacts.
            ET.SubElement(body, "geom", name=oid+"_foot", type="box", mass="0",
                          size=numbers([r*.68,r*.68,.002]), pos=numbers([0,0,.002-obj.height/2]))
            spec = dict(type="cylinder", size=numbers([r,obj.height/2-.002]),pos="0 0 .002")
        ET.SubElement(body, "geom", name=oid, **spec, mass=str(obj.mass),
                      solref=".006 1", rgba=numbers([*color,1]))
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class PandaSim(SimTabletopAdapter):
    PHYSICS_VERSION = physics_version = 3

    def __init__(self):
        self.lift_thresholds = {}
        super().__init__()

    def ready_to_lift(self, oid):
        limit = self.lift_thresholds.get(oid)
        if limit is None:
            return self.opening <= .25
        return self.opening <= .55 and self.contact.get(oid, 0.) >= limit

    def populate(self):
        """Optional scenario override before compiling the physics model."""

    def reset(self):
        super().reset()
        self.populate()
        if not hasattr(self, "model"):
            self.model = model(self.objects)
        self.data = d = mj.MjData(self.model)
        d.ctrl[:7] = d.qpos[:7] = self.kin.q
        d.qpos[7:9] = .04
        d.ctrl[7] = 255
        self.opening = 1.
        self.remainder = 0.
        self.fingers = {self.model.geom(n+"_finger").id for n in ("left","right")}
        self.geom_ids = {self.model.geom(oid).id:oid for oid in self.objects}
        for oid,obj in self.objects.items():
            for i in range(1,len(getattr(obj,"volumes",getattr(obj,"pieces",())))):
                self.geom_ids[self.model.geom(f"{oid}_part{i}").id] = oid
            if hasattr(obj,"outline") or obj.shape not in ("cube","sphere","beam","bar"):
                self.geom_ids[self.model.geom(oid+"_foot").id] = oid
        self.contact = {}
        mj.mj_forward(self.model, d)
        self._read(.04)
        self.ee_vel = [0.]*3
        return self.get_observation()

    def get_observation(self):
        obs = super().get_observation()
        if hasattr(self, "data"):
            obs["robot"].update(finger_slide=round(float(self.data.qpos[7:9].mean()), 5),
                                contacts=dict(self.contact), physics="mujoco")
        return obs

    def _read(self, dt):
        d = self.data
        self.sim_time = d.time
        self.kin.q = d.qpos[:7].copy()
        fk = self.kin.forward_kinematics(self.kin.q)
        self.joint_angles = self.kin.q.round(5).tolist()
        self.tcp_rotation = fk["tcp_rot"]
        self.wrist_cam_pos = fk["wrist_cam_pos"].round(4).tolist()
        tcp = d.site("tcp").xpos
        self.ee_vel = ((tcp-self.ee_pos)/dt).tolist()
        self.ee_pos = tcp.tolist()
        self.joints_3d = {key:d.body(name).xpos.round(4).tolist() for key,name in
                          zip(("base","shoulder","elbow","wrist"),("link0","link1","link4","link7"))}
        self.joints_3d["ee"] = tcp.round(4).tolist()
        self.gripper = float(np.clip(d.qpos[7:9].mean()/.04, 0, 1))
        loads = {}
        pads = {fid:np.zeros(2) for fid in self.fingers}
        wrench = np.zeros(6)
        self.min_obstacle_clearance = (round(math.dist(self.ee_pos,self.obstacle.pos)
                                        - self.obstacle.radius - .04,4) if self.obstacle.active else 1.)
        self.collision_warning = self.min_obstacle_clearance < .045
        for i, c in enumerate(d.contact):
            a,b = c.geom
            if b in self.fingers:
                a,b = b,a
            if a in self.fingers and b in self.geom_ids:
                mj.mj_contactForce(self.model, d, i, wrench)
                pads[a] += [wrench[0],np.linalg.norm(wrench[1:3])]
                pair = loads.setdefault(self.geom_ids[b], {})
                pair[a] = pair.get(a, 0.) + float(wrench[0])
            elif a not in self.geom_ids and b not in self.geom_ids and not {a,b} <= self.fingers:
                self.collision_warning = True
        self.pad_loads = [pads[fid].round(5).tolist() for fid in sorted(pads)]
        self.contact = {oid:round(sum(pair.values()),4) for oid,pair in loads.items()}
        self.grip_force = sum(self.contact.values())
        last = self.held_object_id
        self.held_object_id = next((k for k,p in loads.items() if len(p)==2 and min(p.values())>.12),None)
        self.slip_event = bool(last and not self.held_object_id and self.opening < .4)
        for oid,obj in self.objects.items():
            obj.pos = d.body(oid).xpos.tolist()
            obj.vel = d.joint(oid).qvel[:3].tolist()
            obj.grasped = self.held_object_id == oid
        self._update_zones()

    def servo_command(self, task, dt):
        # Use measured TCP, not the tabletop velocity model, for contact skills.
        error = np.asarray(task.target_ee) - self.ee_pos
        speed = .32 if task.gentle_mode else .44
        delta = error * min(.65, speed*dt/max(1e-9,np.linalg.norm(error)))
        return ActionCommand(*delta.tolist(), gripper_cmd=float(np.clip(
            (task.target_gripper-self.opening)/(3.8*dt),-1,1)), tilt=task.target_tilt,
            source="panda_servo")

    def step(self, cmd, dt):
        if not .001 <= dt <= .1:
            raise ValueError("Invalid simulation period")
        if self.estop_active:
            return self.get_observation()
        d = self.data
        delta = np.array([cmd.dx,cmd.dy,cmd.dz], dtype=float)
        delta *= min(1., dt*self.MAX_EE_SPEED/max(1e-9,np.linalg.norm(delta)))
        xyz = np.clip(self.ee_pos+delta, [-.52,-.32,.045],[.52,.32,.52])
        self.wrist_tilt += (cmd.tilt-self.wrist_tilt)*min(1., dt*10)
        q, _ = self.kin.solve_ik(xyz, self.wrist_tilt, iters=6,rotation=getattr(cmd,"rotation",None))
        d.ctrl[:7] = q
        self.opening = float(np.clip(self.opening+cmd.gripper_cmd*dt*3.8,0,1))
        d.ctrl[7] = self.opening*255
        obs = self.obstacle
        if obs.active and obs.oscillate:
            obs.pos[0] = obs.base_pos[0]+.07*math.sin(d.time*1.4)
            obs.pos[1] = obs.base_pos[1]+.05*math.cos(d.time*1.1)
        d.mocap_pos[0] = obs.pos if obs.active else [0,0,-2]
        self.remainder += dt
        steps = int((self.remainder+1e-10)/.002)
        self.remainder -= steps*.002
        if steps:
            mj.mj_step(self.model,d,nstep=steps)
        mj.mj_forward(self.model,d)
        self._read(dt)
        return self.get_observation()

    def inject_disturbance(self, kind, payload):
        res = super().inject_disturbance(kind,payload)
        if res["ok"] and kind in ("move_object","force_slip"):
            oid = res.get("obj_id") or res["dropped_obj"]
            j = self.data.joint(oid)
            j.qpos[:] = [*self.objects[oid].pos,1,0,0,0]
            j.qvel[:] = 0
            if self.slip_event:
                self.opening = 1.
            mj.mj_forward(self.model,self.data)
        return res

    def rgbd(self, snapshot=None, *, offset=0., sparse=False):
        """Downward optical camera. Include arm occlusion. IDs used solely for shading."""
        if sparse:
            v,u = np.mgrid[0:192:3,0:304:4]
        else:
            v,u = np.indices((192,304))
        rays = np.stack([(u-152)/268,(96-v)/268,-np.ones_like(v)], -1).reshape(-1,3)
        norms = np.linalg.norm(rays,axis=1)
        ids = np.empty(u.size,np.int32)
        distance = np.empty(u.size)
        mj.mj_multiRay(self.model,self.data if snapshot is None else snapshot,np.array([offset,0.,1.]),(rays/norms[:,None]).ravel(),
                       None,1,-1,ids,distance,u.size,2.)
        bgr = (self.model.geom_rgba[ids,2::-1]*255).astype(np.uint8)
        bgr[ids<0] = 0
        intrinsics = [[67,0,38],[0,268/3,32],[0,0,1]] if sparse else [[268,0,152],[0,268,96],[0,0,1]]
        return bgr.reshape(*v.shape,3), (distance/norms).reshape(v.shape), intrinsics
