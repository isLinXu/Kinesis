"""Resumable paired evaluation of the v3 LIBERO closed-loop protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MUJOCO_GL", "glfw")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_lab.dataset import (LIBERO_BENCH_TASKS, _ensure_libero_config, FrozenDINOv2SpatialEncoder,
                              FrozenGroundedTextEncoder, extract_proprio9, get_device)
from jepa_lab.models import KinesisJEPAv2
from jepa_lab.models_v3 import KinesisJEPAv3

FILES = {"v2": "m3_kinesis_jepa_v2.pt", "before": "v3_candidate.pt", "after": "v3_contrast.pt"}
OUT = ROOT / "benchmarks/results/contrast_mujoco"


def load(tag, device):
    path = ROOT / "jepa_lab/checkpoints" / FILES[tag]
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if tag == "v2":
        model = KinesisJEPAv2(blob["stats"], num_tasks=max(8, len(blob.get("meta", {}).get("tasks", []))))
    else:
        model = KinesisJEPAv3(blob["domain_stats"], **blob["config"])
    model.load_state_dict(blob["state_dict"])
    digest = hashlib.sha256()
    for key, val in model.state_dict().items():
        digest.update(key.encode())
        digest.update(val.cpu().contiguous().numpy().tobytes())
    return model.eval().to(device), digest.hexdigest()


def run_episode(env, model, tag, idx, state, init, vision, text, device):
    start = time.perf_counter()
    seed = 100 + (init == 9)
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(state)
    origin = obs["robot0_eef_pos"].copy()
    prev = torch.zeros(1, 7, device=device)
    task_id = torch.tensor([idx], device=device)
    domain = torch.tensor([4], device=device)
    if tag == "v2":
        model.reset_coasting()
    suite, task = LIBERO_BENCH_TASKS[idx]
    limit = 220 if suite == "libero_10" else 185
    disp = 0.
    for step in range(limit):
        if step % 4 == 0:
            imgs = [env.sim.render(camera_name=name, width=128, height=128, depth=False)[::-1].copy()
                    for name in ("agentview", "robot0_eye_in_hand")]
            vis = torch.from_numpy(vision.encode_dual_single(*imgs))[None].to(device)
            pro = torch.from_numpy(extract_proprio9(obs))[None].to(device)
            if tag == "v2":
                pred = model.predict_action_chunk(vis, pro, text, task_id, prev)
                chunk = model.denorm_action(pred)
            else:
                pred = model.predict_action_chunk(vis, pro, text, domain_ids=domain)
                chunk = model.denorm_action(pred, domain_ids=domain)
            chunk = chunk[0].cpu().numpy()
            if not np.isfinite(chunk).all():
                raise ValueError("Nonfinite action")
            chunk = np.clip(chunk, -1., 1.)
            chunk[:, 6] = np.where(chunk[:, 6] >= 0, 1., -1.)
        action = chunk[step % 4]
        if tag == "v2":
            prev = model.norm_action(torch.from_numpy(action)[None].to(device))
        obs, _, done, _ = env.step(action)
        disp = max(disp, float(np.linalg.norm(obs["robot0_eef_pos"]-origin)))
        success = bool(env.check_success())
        if success or done:
            break
    return dict(task=f"{suite}:{task}", init=init, seed=seed, success=success, steps=step+1,
                termination="success" if success else "env_done" if done else "step_limit",
                max_eef_disp_m=round(disp, 5), seconds=round(time.perf_counter()-start, 2))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=FILES, default=list(FILES))
    parser.add_argument("--device")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device) if args.device else get_device()
    _ensure_libero_config()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite import macros
    if macros.IMAGE_CONVENTION != "opengl":
        raise RuntimeError("Expected OpenGL image convention")
    from mujoco import __version__ as mujoco_version
    OUT.mkdir(parents=True, exist_ok=True)
    vision = FrozenDINOv2SpatialEncoder(device=device)
    language = FrozenGroundedTextEncoder()
    suites = benchmark.get_benchmark_dict()
    data = torch.load(ROOT / "jepa_lab/data/kinesis_jepa_dataset.pt", map_location="cpu", weights_only=False)
    seen = {(ep["task_spec"], int(ep["init_idx"])) for ep in data["episodes"] if ep["split"] == "train"}
    for tag in args.models:
        model, digest = load(tag, device)
        dest = OUT / (tag+".json")
        report = dict(model=FILES[tag], weights=digest, device=str(device), mujoco=mujoco_version,
                      domain_id=None if tag == "v2" else 4, image_size=128, execute=4, episodes=[])
        if dest.is_file():
            old = json.loads(dest.read_text())
            if {**old, "episodes": []} != report:
                raise RuntimeError(f"Refusing to mix incompatible runs in {dest}")
            report = old
        completed = {(r["task"], r["init"]) for r in report["episodes"]}
        for idx, (suite, tid) in enumerate(LIBERO_BENCH_TASKS):
            if tag == "v2" and idx % 2:
                continue
            spec = f"{suite}:{tid}"
            remaining = [i for i in (3,9) if (spec,i) not in completed]
            if not remaining:
                continue
            task = suites[suite]().get_task(tid)
            states = torch.load(Path(get_libero_path("init_states")) / task.problem_folder /
                                task.init_states_file, weights_only=False)
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            text = torch.from_numpy(language.encode_texts([task.language])).to(device)
            print("Starting", tag, spec, device, flush=True)
            env = OffScreenRenderEnv(bddl_file_name=str(bddl), use_camera_obs=False,
                                     camera_heights=128, camera_widths=128)
            try:
                for init in remaining:
                    r = run_episode(env, model, tag, idx, states[init], init, vision, text, device)
                    r.update(in_local_train=(spec, init) in seen, instruction=task.language)
                    report["episodes"].append(r)
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
                    tmp.replace(dest)
                    print(tag, len(report["episodes"]), r, flush=True)
            finally:
                env.close()


if __name__ == "__main__":
    main()
