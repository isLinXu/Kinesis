"""Open-loop replay of logged commands without the teacher, network or planner."""
import sys
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_scene import CompoundPanda
from rua.interaction import camera,inputs
from rua.interaction_data import read
from rua.embodiment import ActionCommand


def verify(path):
    data = read(path)
    seed = int(data["session"])
    if "scene_version" in data:
        from rua.shape_world import ShapeWorld
        if data["scene_version"]!=15:
            raise ValueError("unknown scene")
        env = ShapeWorld(seed)
    else:
        env = CompoundPanda(seed)
    checked = 0
    for t,act in enumerate(data["action"]):
        frame = data["frame"][t]
        if frame==checked:
            if abs(data["frame_time"][frame]-env.sim_time)>1e-6:
                raise ValueError((seed,t,"camera time"))
            rgb,depth = camera(env)
            if not np.array_equal(rgb,data["rgb"][frame]) or not np.array_equal(depth,data["depth"][frame]):
                raise ValueError((seed,t,"RGB-D mismatch"))
            checked += 1
        before = inputs(env,[0,0,0])[:11]
        if abs(data["time"][t]-env.sim_time)>1e-6 or not np.allclose(before,data["state"][t,:11],rtol=0,atol=1e-6):
            raise ValueError((seed,t,"pre-action state"))
        cmd = ActionCommand(*map(float,act[:3]),gripper_cmd=float(act[3]),source="visual_replay")
        cmd.rotation = data["rotation"][t]
        env.step(cmd,.04)
        if (bool(env.held_object_id)!=data["held"][t] or
                not np.allclose(env.ee_pos,data["after"][t],atol=1e-6,rtol=0) or
                not np.allclose(env.joint_angles,data["joints"][t],atol=1e-6,rtol=0)):
            raise ValueError((seed,t,"post-action state"))
    if checked!=len(data["rgb"]):
        raise ValueError("missing frames")
    print(seed,len(data["action"]),checked,flush=True)
    result = dict(seed=seed,steps=len(data["action"]),frames=checked,held_steps=int(data["held"].sum()))
    if "scene_version" in data:
        result["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return result


def check_manifest(manifest,results):
    expected = sorted((r for r in manifest["episodes"] if r["file"]),key=lambda r:r["seed"])
    if len(results)!=len(expected):
        raise ValueError("manifest length mismatch")
    for row,record in zip(expected,results):
        keys = ("seed","steps","frames","sha256") if manifest.get("version")==15 else ("seed","steps","frames")
        if any(row[key]!=record[key] for key in keys):
            raise ValueError("manifest mismatch")


if __name__=="__main__":
    root = Path(sys.argv[1])
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["source"]!="mujoco":
        raise ValueError("only simulator commands can be replayed")
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(verify,sorted(root.glob("*.npz"))))
    check_manifest(manifest,results)
    with open(sys.argv[2],"x") as f:
        json.dump(results,f,indent=2)
