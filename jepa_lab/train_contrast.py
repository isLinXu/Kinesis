"""Fine-tune an isolated v3 candidate and compare identical held-out windows."""
import argparse
import json
import math
import numpy as np
import torch
import torch.nn.functional as F

from .train_v3 import ROOT, MultiDomainCorpus, KinesisJEPAv3, evaluate_v3_per_domain, run_training_stage


@torch.no_grad()
def evaluate(model, corpus, device):
    torch.manual_seed(71)
    scores = evaluate_v3_per_domain(model, corpus, device, 128)
    checks = {}
    for d, rows in corpus.val_arr_by_dom.items():
        blocks = []
        wrong = np.roll(rows, len(rows)//2, axis=0)
        for start in range(0, len(rows), 128):
            b = corpus.gather_batch(rows[start:start+128], device)
            other = corpus.gather_batch(wrong[start:start+128], device)
            ids = b["domain_id"]
            z = model.encode(b["vis_t"], b["pro_t"], ids)
            target = model.encode_target(b["vis_f"], b["pro_f"], ids)
            def score(actions):
                pred = model.rollout_latent(z, model.norm_action(actions, ids), ids, b["dt"])[-1]
                return F.cosine_similarity(pred, target)
            correct, shifted = score(b["act_seq"]), score(other["act_seq"])
            blocks.append(torch.stack([F.cosine_similarity(z, target), correct, shifted,
                                       (correct > shifted).float()], dim=1))
        means = torch.cat(blocks).mean(0).tolist()
        checks[corpus.id_to_domain[d]] = dict(n=len(rows), persistence=means[0], recorded=means[1],
                                            shifted=means[2], win_rate=means[3])
    scores["action_control"] = checks
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--contrast", type=float, default=1.)
    p.add_argument("--spread", type=float, default=1.5)
    p.add_argument("--control", action="store_true", help="Matched update budget without auxiliary losses")
    args = p.parse_args()
    if args.control:
        args.contrast = args.spread = 0.
    stage = "control" if args.control else "contrast"
    if min(args.epochs, args.steps, args.threads) < 1 or args.batch < 3:
        p.error("Invalid training budget")
    if not all(math.isfinite(x) and x >= 0 for x in (args.contrast, args.spread)):
        p.error("Loss weights must be finite and nonnegative")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    directory = ROOT / "jepa_lab/checkpoints"
    base = torch.load(directory / "v3_candidate.pt", map_location="cpu", weights_only=True)
    corpus = MultiDomainCorpus()
    for key, val in corpus.domain_stats.items():
        torch.testing.assert_close(val, base["domain_stats"][key])
    model = KinesisJEPAv3(base["domain_stats"], **base["config"])
    model.load_state_dict(base["state_dict"])
    model.to(device)
    info = run_training_stage(model, corpus, device, stage, dict(enumerate(
        [.135, .105, .10, .135, .22, .105, .20])), args.epochs, args.steps, args.batch,
        .0002, 1.35, 1.1, 1.3, .5, .3, ema_decay=.965, seed=72,
        w_contrast=args.contrast, w_spread=args.spread, monitor_auxiliary=True)
    if not math.isfinite(info["final_loss"]):
        raise RuntimeError("Nonfinite loss")
    result = dict(base="v3_candidate.pt", seed=72, args=vars(args), training=info)
    # Write the completed model atomically before the separate evaluation pass.
    path = directory / f"v3_{stage}.pt"
    def save(metrics):
        tmp = path.with_suffix(".tmp.pt")
        torch.save({**base, "stage": stage, "train_info": info, "eval_offline": metrics,
                    "state_dict": model.state_dict()}, tmp)
        tmp.replace(path)
    save({})
    print("Saved", path, flush=True)
    result["evaluation"] = evaluate(model, corpus, device)
    save(result["evaluation"])
    (ROOT / "benchmarks/results" / f"v3_{stage}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["evaluation"]["real_robot_avg"], result["evaluation"]["sim_avg"])


if __name__ == "__main__":
    main()
