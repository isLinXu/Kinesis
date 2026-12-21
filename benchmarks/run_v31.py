"""Paired direct and model-predictive control on the JEPA LIBERO protocol."""
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "glfw")
from benchmarks.v31_diagnostics import Diagnostics, failure_stage
from jepa_lab.dataset import (LIBERO_BENCH_TASKS, _ensure_libero_config, FrozenDINOv2SpatialEncoder,
                              FrozenGroundedTextEncoder, extract_proprio9, get_device)
from jepa_lab.models_v3 import KinesisJEPAv3
from jepa_lab.v31 import ControlHeads, features, candidates, select, rollout_delta

OUT = ROOT/"benchmarks/results/v31_mujoco.json"


def plan(base, heads, vis, pro, text, step, mpc):
    ids = torch.full((1,), 4, dtype=torch.long, device=vis.device)
    z = base.encode(vis, pro, ids)
    h = heads.context(features(z,base.norm_proprio(pro,ids),text,ids.new_tensor([step])))
    a = heads.policy(h)
    choices = candidates(a) if mpc else a
    dz = rollout_delta(base, z.expand(len(choices),-1), choices)
    pred = heads.predict(h.expand(len(choices),-1), choices, dz)
    index = select(choices, pred, heads.goal(h)) if mpc else 0
    return choices[index].cpu().numpy(), pred[index].cpu().numpy(), index


def episode(env, state, init, suite, vision, base, heads, text, mpc):
    seed = 100+int(init==9)
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(state)
    diag = Diagnostics(env)
    changes = close = plans = 0
    errors = []
    for step in range(220 if suite=="libero_10" else 185):
        if step%4==0:
            imgs = [env.sim.render(camera_name=name,width=128,height=128,depth=False)[::-1].copy()
                    for name in ("agentview","robot0_eye_in_hand")]
            vis = torch.from_numpy(vision.encode_dual_single(*imgs))[None].to(text.device)
            p = extract_proprio9(obs)
            pro = torch.from_numpy(p)[None].to(text.device)
            a, prediction, idx = plan(base,heads,vis,pro,text,step,mpc)
            if not np.isfinite(a).all():
                raise ValueError("Invalid policy output")
            changes += int(idx!=0)
            plans += 1
        action = a[step%4]
        close += int(action[6]>0)
        obs,_,done,_ = env.step(action)
        diag.update(obs, step+1)
        if step%4==3:
            end = extract_proprio9(obs)
            errors.append([float(np.linalg.norm(end[:3]-p[:3]-prediction[:3]*.05))*1000,
                           float(abs(abs(end[7]-end[8])-prediction[3]*.08))*1000])
        success = bool(env.check_success())
        if success or done:
            break
    return dict(init=init,seed=seed,mpc=mpc,steps=step+1,success=success,targets=diag.targets,
                termination="success" if success else "env_done" if done else "step_limit",
                stage=failure_stage(diag.targets,success),plans=plans,changes=changes,close_steps=close,
                full_chunks=len(errors),mean_errors_mm=np.mean(errors,axis=0).tolist() if errors else None)


@torch.no_grad()
def main():
    _ensure_libero_config()
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    import mujoco
    from robosuite import macros
    if macros.IMAGE_CONVENTION!="opengl":
        raise ValueError("Expected OpenGL image convention")
    torch.set_num_threads(2)
    device=get_device()
    vision=FrozenDINOv2SpatialEncoder(device=device)
    language=FrozenGroundedTextEncoder()
    path=ROOT/"jepa_lab/checkpoints/v31.pt"
    blob=torch.load(path,map_location="cpu",weights_only=True)
    base=KinesisJEPAv3(blob["domain_stats"],**blob["config"])
    heads=ControlHeads()
    for net,key in ((base,"state_dict"),(heads,"heads")):
        net.load_state_dict(blob[key])
        net.eval().to(device)
    report=dict(checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(),device=str(device),
                mujoco=mujoco.__version__,domain=4,horizon=4,candidates=9,diagnostics="finger_and_pad",episodes=[])
    if OUT.exists():
        old=json.loads(OUT.read_text())
        if {**old,"episodes":[]} != report:
            raise ValueError("Incompatible previous results")
        report=old
    done={(r["task"],r["init"],r["mpc"]) for r in report["episodes"]}
    suites=benchmark.get_benchmark_dict()
    for suite,tid in LIBERO_BENCH_TASKS:
        spec=f"{suite}:{tid}"
        remaining=[(i,m) for i in (3,9) for m in (False,True) if (spec,i,m) not in done]
        if not remaining:
            continue
        task=suites[suite]().get_task(tid)
        states=torch.load(Path(get_libero_path("init_states"))/task.problem_folder/task.init_states_file,
                          weights_only=False)
        bddl=Path(get_libero_path("bddl_files"))/task.problem_folder/task.bddl_file
        text=torch.from_numpy(language.encode_texts([task.language])).to(device)
        env=OffScreenRenderEnv(bddl_file_name=str(bddl),use_camera_obs=False,camera_heights=128,camera_widths=128)
        try:
            for init,mpc in remaining:
                row=episode(env,states[init],init,suite,vision,base,heads,text,mpc)
                row.update(task=spec,instruction=task.language)
                report["episodes"].append(row)
                tmp=OUT.with_suffix(".tmp")
                tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
                tmp.replace(OUT)
                print(len(report["episodes"]),spec,init,mpc,row["stage"],row["changes"],flush=True)
        finally:
            env.close()


if __name__=="__main__":
    main()
