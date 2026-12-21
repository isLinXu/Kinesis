"""Collect DAgger labels. Expert actions are queried on the actual visited states."""
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
import torch
from benchmarks.official.suite_libero import LiberoPolicyController, UniversalJEPAMPC
from benchmarks.v31_diagnostics import Diagnostics
from jepa_lab.dataset import (LIBERO_BENCH_TASKS, _ensure_libero_config, FrozenDINOv2SpatialEncoder,
                              FrozenGroundedTextEncoder, extract_proprio9, get_device)
from jepa_lab.models_v3 import KinesisJEPAv3
from jepa_lab.v31 import ControlHeads, features
from jepa_lab.protocol_v32 import COLLECT, TEST, LOG, CKPT


def tactile(env, sides):
    """Two simulated touch bits. No target identity or coordinates."""
    active = set()
    for i in range(env.sim.data.ncon):
        c = env.sim.data.contact[i]
        for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if sides[a][1] and not sides[b][0].startswith(("robot0_", "gripper0_")):
                active.add(sides[a][1])
    return [int("left" in active), int("right" in active)]


class Lab:
    def __init__(self):
        _ensure_libero_config()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from robosuite import macros
        if macros.IMAGE_CONVENTION != "opengl":
            raise ValueError("Unexpected camera convention")
        self.env_cls = OffScreenRenderEnv
        self.path = get_libero_path
        self.suites = benchmark.get_benchmark_dict()
        torch.set_num_threads(2)
        self.device = get_device()
        self.vision = FrozenDINOv2SpatialEncoder(device=self.device)
        self.language = FrozenGroundedTextEncoder()
        self.digest = hashlib.sha256(CKPT.read_bytes()).hexdigest()
        blob = torch.load(CKPT, map_location="cpu", weights_only=True)
        self.base = KinesisJEPAv3(blob["domain_stats"], **blob["config"])
        self.heads = ControlHeads()
        for net, key in ((self.base,"state_dict"), (self.heads,"heads")):
            net.load_state_dict(blob[key])
            net.eval().to(self.device)

    def task(self, suite, tid):
        task = self.suites[suite]().get_task(tid)
        states = torch.load(Path(self.path("init_states"))/task.problem_folder/task.init_states_file,
                            weights_only=False)
        bddl = Path(self.path("bddl_files"))/task.problem_folder/task.bddl_file
        text = torch.from_numpy(self.language.encode_texts([task.language])).to(self.device)
        for i in TEST:
            if any(np.array_equal(states[i], states[j]) for j in range(len(states)) if j != i):
                raise ValueError(f"Duplicate initial state {i}")
        env = self.env_cls(bddl_file_name=str(bddl), use_camera_obs=False,
                           camera_heights=128, camera_widths=128)
        return env, states, text, task.language

    def encode(self, env, obs, text, step):
        imgs = [env.sim.render(camera_name=name, width=128, height=128, depth=False)[::-1].copy()
                for name in ("agentview", "robot0_eye_in_hand")]
        vis = torch.from_numpy(self.vision.encode_dual_single(*imgs))[None].to(self.device)
        pro = torch.from_numpy(extract_proprio9(obs))[None].to(self.device)
        ids = torch.tensor([4], device=self.device)
        z = self.base.encode(vis, pro, ids)
        h = self.heads.context(features(z, self.base.norm_proprio(pro, ids), text, ids.new_tensor([step])))
        return h, z


def collect(lab, env, state, text, spec, init):
    seed = 3200+init
    rng = np.random.default_rng(seed)
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(state)
    expert = LiberoPolicyController(env, UniversalJEPAMPC(action_scale=.05, cem_samples=24,
                                                         cem_elites=5, cem_iters=2, horizon=4))
    expert.reset()
    diag = Diagnostics(env)
    chunks = []
    budget = 220 if spec.startswith("libero_10:") else 185
    for step in range(budget):
        if step % 4 == 0:
            h, z = lab.encode(env, obs, text, step)
            proposal = lab.heads.policy(h)[0].cpu().numpy()
            teacher = rng.random() < COLLECT[init]
            row = dict(step=step, h=h[0].cpu(), z=z[0].cpu(), p=extract_proprio9(obs),
                       touch=tactile(env, diag.sides), teacher=bool(teacher), proposal=proposal,
                       labels=[], actions=[], phases=[])
        correction, meta = expert.step(obs)
        correction = np.clip(correction, -1., 1.).astype(np.float32)
        action = correction if teacher else proposal[step%4]
        row["labels"].append(correction)
        row["actions"].append(action)
        row["phases"].append(meta["phase"])
        obs, _, done, _ = env.step(action)
        if step%4 == 3:
            row.update(end=extract_proprio9(obs), next_touch=tactile(env, diag.sides))
            for key in ("labels","actions","proposal","p","end","touch","next_touch"):
                row[key] = torch.tensor(np.asarray(row[key]), dtype=torch.float32)
            chunks.append(row)
        success = bool(env.check_success())
        if done or success:
            break
    return dict(task=spec, init=init, beta=COLLECT[init], seed=seed, success=success, steps=step+1,
                base=lab.digest, state=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(), chunks=chunks)


@torch.no_grad()
def main():
    lab = Lab()
    LOG.mkdir(parents=True, exist_ok=True)
    for suite, tid in LIBERO_BENCH_TASKS:
        spec = f"{suite}:{tid}"
        env, states, text, _ = lab.task(suite, tid)
        try:
            for init in COLLECT:
                path = LOG/f"{suite}_{tid}_{init}.pt"
                if path.exists():
                    continue
                result = collect(lab, env, states[init], text, spec, init)
                tmp = path.with_suffix(".tmp.pt")
                torch.save(result, tmp)
                tmp.replace(path)
                print(spec,init,len(result["chunks"]),result["success"],flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
