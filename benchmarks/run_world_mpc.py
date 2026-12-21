"""Offline paired decision probes. No robot commands or success-rate claims."""
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from jepa_lab.train_v3 import MultiDomainCorpus
from rua.config import JEPAConfig
from rua.embodiment import ActionCommand, SimTabletopAdapter
from rua.jepa import ActionConditionedJEPA
from rua.real_models import RealModelHub
from rua.vision_sync import Sample
from rua.world_mpc import linearize


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    hub = RealModelHub()
    hub.device = "cpu"
    loaded = hub.load_jepa_v2(str(ROOT / "jepa_lab/checkpoints/v3_candidate.pt"))
    if loaded["status"] != "ready" or loaded["stage"] != "adapt":
        raise RuntimeError(loaded)
    model = hub._jepa_v2
    corpus = MultiDomainCorpus()
    report = {"stage": loaded["stage"], "domains": {}}
    for d, rows in corpus.val_arr_by_dom.items():
        scores = []
        # Break temporal correspondence across the full domain, not adjacent windows.
        wrong_rows = np.roll(rows, len(rows) // 2, axis=0)
        for start in range(0, len(rows), 128):
            chunk = rows[start:start+128]
            mismatch = corpus.gather_batch(wrong_rows[start:start+128], torch.device("cpu"))
            b = corpus.gather_batch(chunk, torch.device("cpu"))
            ids = b["domain_id"]
            z = model.encode(b["vis_t"], b["pro_t"], ids)
            target = model.encode_target(b["vis_f"], b["pro_f"], ids)
            a = model.norm_action(b["act_seq"], ids)
            def cosine(actions):
                out = model.rollout_latent(z, actions, ids, b["dt"])[-1]
                return F.cosine_similarity(out, target)
            scores.append(torch.stack([F.cosine_similarity(z, target), cosine(a),
                                       cosine(model.norm_action(mismatch["act_seq"], ids))], dim=1))
        avg = torch.cat(scores).mean(0).tolist()
        report["domains"][corpus.id_to_domain[d]] = dict(n=len(rows), persistence=avg[0],
                                                            recorded=avg[1], shuffled=avg[2])
    print("Validation", report, flush=True)

    # Replay the displacement of 16-step held-out LIBERO segments at a shared
    # tabletop origin. This is a local direction test, not a physics rollout.
    rows = corpus.val_arr_by_dom[6]
    b = corpus.gather_batch(rows, torch.device("cpu"))
    cfg = JEPAConfig()
    planner = ActionConditionedJEPA(cfg)
    obs = SimTabletopAdapter().get_observation()
    obs["robot"]["state_source"] = "simulation"
    origin = np.array(obs["robot"]["ee_pos"])
    # Test the actual runtime coupling on a virtual 25 Hz clock, not just the kernel.
    sync = hub.vision_sync
    sync.mpc_dt = .04
    kin = SimTabletopAdapter().kin
    robot = obs["robot"]
    rotation = kin.forward_kinematics(robot["joint_angles"])["tcp_rot"]
    with patch("time.monotonic") as clock:
        for seq in (1, 2):
            clock.return_value = 1 + seq*.04
            sync.record(seq, clock.return_value, robot, rotation, ActionCommand())
            cap = sync.capture(clock.return_value, "fixture", seq)
            features = b["vis_t"][seq].numpy()
            hub._fuse_pair(model, sync, "exo", cap, features[:448])
            result = hub._fuse_pair(model, sync, "wrist", cap, features[448:])
            assert result is not None and result[1]["steps"] == seq-1
            assert sync.hint is not None and np.isfinite(sync.hint.action_basis).all()
    report["fusion_checked"] = True
    cases = []
    for i in np.linspace(0, len(rows)-1, 160, dtype=int):
        v, p = b["vis_t"][i:i+1], b["pro_t"][i:i+1]
        delta = (b["pro_f"][i,:3]-p[0,:3]).numpy()
        dist = np.linalg.norm(delta)
        if dist < .02:
            continue
        goal = origin + delta * min(1., .20/dist)
        frame = Sample(int(i), 0., "simulation", tuple(p[0].tolist()), (), 0.)
        hint = linearize(model, v, p, model.encode(v, p), frame, .04)
        def plan(enabled):
            planner.rng = np.random.default_rng(42 + i)
            planner._warm_action_mean = None
            cfg.visual_mpc_weight = float(enabled)
            planner.world_hint = replace(hint, at=time.monotonic(), origin=tuple(origin))
            out = planner.plan_action(obs, goal.tolist(), 1., dt=.04)
            progress = dist_to_goal - np.linalg.norm(goal - origin - out.action[:3])
            return out, float(progress * 1000)
        dist_to_goal = np.linalg.norm(goal - origin)
        baseline, before = plan(False)
        assisted, after = plan(True)
        if assisted.collision_risk > baseline.collision_risk:
            raise RuntimeError("Collision risk increased")
        cases.append(dict(index=int(i), baseline_mm=before, assisted_mm=after,
                          **planner.metrics.visual_mpc))
    assert cases
    assert not any(c["baseline_mm"] > 0 >= c["assisted_mm"] for c in cases)
    report["mpc"] = dict(retreat_vetoes=sum(c.get("veto") == "retreat" for c in cases),
                         cases=len(cases), applied=sum(c["applied"] for c in cases),
                         changed=sum(c["changed"] for c in cases),
                         mean_baseline_mm=float(np.mean([c["baseline_mm"] for c in cases])),
                         mean_assisted_mm=float(np.mean([c["assisted_mm"] for c in cases])))
    print(report["mpc"])
    report["probes"] = cases
    (ROOT / "benchmarks/results/v3_world_mpc.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
