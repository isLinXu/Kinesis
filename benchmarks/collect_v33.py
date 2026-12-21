"""Sequential DAgger collection with training-only object and phase labels."""
import argparse
import hashlib
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.collect_v32 import Lab, tactile, LiberoPolicyController, UniversalJEPAMPC
from benchmarks.official.suite_libero import _drawer_info_from_region, _resolve_mujoco_pos
from benchmarks.v31_diagnostics import Diagnostics
from jepa_lab.dataset import LIBERO_BENCH_TASKS, extract_proprio9
from jepa_lab.protocol_v33 import LOG, checkpoint, starts, BETA, digest


def objects(env, goal):
    op, src, dst = goal
    if op == "open":
        drawer = _drawer_info_from_region(env.sim, src)
        pos = drawer["handle_pos"]
        return pos.copy(), pos + drawer["open_dir"]*(.14+drawer["q"]), -drawer["q"]
    pos = _resolve_mujoco_pos(env.env, src)
    goal_pos = _resolve_mujoco_pos(env.env, dst)
    if pos is None or goal_pos is None:
        raise ValueError(f"Unresolved training label {goal}")
    return pos.copy(), goal_pos.copy(), 0.


def collect(lab, model, env, state, text, language, spec, init, rnd):
    seed = 3300 + init
    rng = np.random.default_rng(seed)
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(state)
    expert = LiberoPolicyController(env, UniversalJEPAMPC(action_scale=.05, cem_samples=24,
                                                         cem_elites=5, cem_iters=2, horizon=4))
    expert.reset()
    diag = Diagnostics(env)
    rows, memory = [], {}
    disturbed = False
    for step in range(220 if spec.startswith("libero_10:") else 185):
        if step%4 == 0:
            h,z = lab.encode(env,obs,text,step)
            p = extract_proprio9(obs)
            touch = tactile(env,diag.sides)
            if model is None:
                proposal = lab.heads.policy(h)[0]
            else:
                proposal,_ = model.plan(lab.base,lab.heads,h,z,p,touch,memory,language,"adaptive")
            proposal = proposal.cpu().numpy()
            teacher = rng.random() < BETA[rnd]
            goal = expert.subgoals[min(expert.sg_idx,len(expert.subgoals)-1)]
            pos,dst,travel = objects(env,goal)
            # Simulate one failed grasp for recovery supervision, never in evaluation.
            disrupt = (not disturbed and rnd==2 and expert.phase=="grasp"
                       and expert.phase_t>=6 and goal[0]!="open")
            disturbed |= disrupt
            row = dict(step=step,h=h[0].cpu(),z=z[0].cpu(),p=p,touch=touch,teacher=bool(teacher),
                       disrupted=disrupt,drawer=goal[0]=="open",source=goal[1],pos=pos,dst=dst,
                       travel=travel,phase=expert.phase,actions=[],labels=[])
        label,_ = expert.step(obs)
        label = np.clip(label,-1.,1.).astype(np.float32)
        action = (label if teacher else proposal[step%4]).copy()
        if disrupt:
            action[6] = -1.
        row["actions"].append(action)
        row["labels"].append(label)
        obs,_,done,_ = env.step(action)
        if step%4 == 3:
            if disrupt:
                # Relabel the next visited state from a fresh approach to the same object.
                expert.phase, expert.phase_t = "approach", 0
            endpos,_,endtravel = objects(env,goal)
            row.update(endpos=endpos,endtravel=endtravel,end=extract_proprio9(obs),
                       next_touch=tactile(env,diag.sides))
            for k in ("p","touch","pos","dst","actions","labels","endpos","end","next_touch"):
                row[k] = torch.tensor(np.asarray(row[k]),dtype=torch.float32)
            rows.append(row)
        success = bool(env.check_success())
        if done or success:
            break
    return dict(task=spec,init=init,round=rnd,beta=BETA[rnd],seed=seed,base=lab.digest,
                learner=digest(checkpoint(1)) if rnd==2 else lab.digest,
                state=hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
                steps=step+1,success=success,chunks=rows)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("round",type=int,choices=(1,2))
    rnd = parser.parse_args().round
    lab = Lab()
    model = None
    if rnd==2:
        from jepa_lab.v33 import load
        model = load(1,lab)
    LOG.mkdir(parents=True,exist_ok=True)
    for suite,tid in LIBERO_BENCH_TASKS:
        spec = f"{suite}:{tid}"
        remaining = [(i,LOG/f"{suite}_{tid}_{i}.pt") for i in starts(rnd,spec)]
        pending = [(i,path) for i,path in remaining if not path.exists()]
        if not pending:
            continue
        env,states,text,lang = lab.task(suite,tid)
        try:
            for init,path in pending:
                ep = collect(lab,model,env,states[init],text,lang,spec,init,rnd)
                tmp = path.with_suffix(".tmp.pt")
                torch.save(ep,tmp)
                tmp.replace(path)
                print(spec,init,len(ep["chunks"]),ep["success"],flush=True)
        finally:
            env.close()


if __name__=="__main__":
    main()
