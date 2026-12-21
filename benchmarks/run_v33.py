"""Matched gate and recovery ablations. Object labels below are metrics only."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_v32 import Lab, tactile
from benchmarks.collect_v33 import objects
from benchmarks.run_v32 import run_arms
from benchmarks.v31_diagnostics import Diagnostics, failure_stage
from jepa_lab.dataset import extract_proprio9
from jepa_lab.protocol_v33 import ARMS, ROOT, checkpoint
from jepa_lab.v33 import load


def episode(lab,env,state,text,spec,init,arm,model,language):
    seed = 4100+init
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(state)
    diag = Diagnostics(env)
    goals = env.env.parsed_problem["goal_state"]
    # For multi-object tasks active object identity is ambiguous at evaluation.
    goal = None
    if len(goals)==1:
        op,src,*rest = goals[0]
        goal = (op.lower(),src,rest[0] if rest else None)
    plans, errors, memory = [], [], {}
    retry_events = []
    for step in range(220 if spec.startswith("libero_10:") else 185):
        if step%4==0:
            h,z = lab.encode(env,obs,text,step)
            actions,info = model.plan(lab.base,lab.heads,h,z,extract_proprio9(obs),
                                      tactile(env,diag.sides),memory,language,arm)
            chunk = actions.cpu().numpy()
            if not np.isfinite(chunk).all() or np.abs(chunk).max()>1.00001:
                raise ValueError("Invalid control")
            plans.append(info)
            if info["retry"]=="clear":
                retry_events.append(dict(step=step,contact=False,grasp=False))
            if goal:
                start = objects(env,goal)[0]
        obs,_,done,_ = env.step(chunk[step%4])
        before = [(t["contact_steps"],t["grasp_steps"]) for t in diag.targets]
        diag.update(obs,step+1)
        if retry_events and step-retry_events[-1]["step"]<32:
            for t,(c,g) in zip(diag.targets,before):
                retry_events[-1]["contact"] |= t["contact_steps"]>c
                retry_events[-1]["grasp"] |= t["grasp_steps"]>g
        if step%4==3 and goal:
            actual = objects(env,goal)[0]-start
            errors.append([float(np.linalg.norm(actual-info["motion"])*1000),
                           float(np.linalg.norm(actual)*1000)])
        success = bool(env.check_success())
        if done or success:
            break
    moving = [e for e in errors if e[1]>5]
    return dict(task=spec,init=init,seed=seed,steps=step+1,success=success,
                state=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
                termination="success" if success else "env_done" if done else "step_limit",
                stage=failure_stage(diag.targets,success),targets=diag.targets,plans=len(plans),
                choices=dict(Counter(p["choice"] for p in plans)),
                reasons=dict(Counter(p["reason"] for p in plans)),
                phases=dict(Counter(p["phase"] for p in plans)),
                recovery=sum(p["retry"] is not None for p in plans),retries=retry_events,
                place=sum(p["phase"] in ("place","release") for p in plans),
                mean_uncertainty=float(np.mean([p["uncertainty"] for p in plans])),
                windows=len(errors),errors_mm=np.mean(errors,axis=0).tolist() if errors else None,
                moving=len(moving),moving_mm=np.mean(moving,axis=0).tolist() if moving else None)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    lab = Lab()
    run_arms(lab,args.arms,load(2,lab),ROOT/"benchmarks/results/v33",checkpoint(2),episode)


if __name__=="__main__":
    main()
