"""Resumable paired comparison on independent LIBERO starts."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_v32 import Lab, tactile
from benchmarks.v31_diagnostics import Diagnostics, failure_stage
from jepa_lab.dataset import LIBERO_BENCH_TASKS, extract_proprio9
from jepa_lab.protocol_v32 import ROOT, MODEL, TEST, ARMS

OUT = ROOT / "benchmarks/results/v32"


def episode(lab, env, state, text, spec, init, arm, model, language=None):
    seed = 4100+init
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(state)
    diag = Diagnostics(env)
    memory = {}
    plans = []
    for step in range(220 if spec.startswith("libero_10:") else 185):
        if step % 4 == 0:
            h, z = lab.encode(env, obs, text, step)
            if arm == "v31":
                actions = lab.heads.policy(h)[0]
                info = dict(choice="policy", reason="direct")
            else:
                actions, info = model.plan(lab.base, lab.heads, h, z, extract_proprio9(obs),
                                           tactile(env, diag.sides), memory, arm)
            chunk = actions.cpu().numpy()
            if not np.isfinite(chunk).all() or np.abs(chunk).max()>1.00001:
                raise ValueError("Invalid control")
            plans.append(info)
        obs, _, done, _ = env.step(chunk[step%4])
        diag.update(obs, step+1)
        success = bool(env.check_success())
        if success or done:
            break
    return dict(task=spec, init=init, seed=seed, steps=step+1, success=success,
                state=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
                termination="success" if success else "env_done" if done else "step_limit",
                stage=failure_stage(diag.targets, success), targets=diag.targets, plans=len(plans),
                choices=dict(Counter(p["choice"] for p in plans)),
                reasons=dict(Counter(p["reason"] for p in plans)),
                recovery=sum(p.get("recovery",False) for p in plans),
                place=sum(p.get("place",False) for p in plans),
                mean_uncertainty=float(np.mean([p["uncertainty"] for p in plans])) if model else None)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    lab = Lab()
    model = None
    if set(args.arms)-{"v31"}:
        from jepa_lab.v32 import Controller
        blob = torch.load(MODEL, map_location="cpu", weights_only=True)
        if blob["base"] != lab.digest:
            raise ValueError("Base weights mismatch")
        model = Controller()
        model.load_state_dict(blob["model"])
        model.to(lab.device).eval()
    run_arms(lab, args.arms, model, OUT, MODEL, episode)


def run_arms(lab, arms, model, out, model_path, evaluate):
    """Persist matched episodes after each trial, with one file per arm."""
    import mujoco
    out.mkdir(parents=True, exist_ok=True)
    reports = {}
    completed = set()
    for arm in arms:
        dest = out/f"{arm}.json"
        report = dict(arm=arm, device=str(lab.device), mujoco=mujoco.__version__, base=lab.digest,
                      model=None if arm=="v31" else hashlib.sha256(model_path.read_bytes()).hexdigest(),
                      episodes=[])
        if dest.exists():
            old = json.loads(dest.read_text())
            if {**old, "episodes":[]} != report:
                raise ValueError(f"Incompatible run {arm}")
            report = old
        reports[arm] = report
        completed.update((r["task"],r["init"],arm) for r in report["episodes"])
    for suite, tid in LIBERO_BENCH_TASKS:
        spec = f"{suite}:{tid}"
        pending = [(i,a) for i in TEST for a in arms if (spec,i,a) not in completed]
        if not pending:
            continue
        env, states, text, language = lab.task(suite,tid)
        try:
            for init, arm in pending:
                row = evaluate(lab,env,states[init],text,spec,init,arm,None if arm=="v31" else model, language)
                row["instruction"] = language
                report = reports[arm]
                report["episodes"].append(row)
                dest = out/f"{arm}.json"
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
                tmp.replace(dest)
                print(arm,len(report["episodes"]),spec,init,row["stage"],flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
