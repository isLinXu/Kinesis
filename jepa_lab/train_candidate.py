"""Reproducible seven-domain offline comparison, separate from deployment weights."""
import argparse
import json
import math
from pathlib import Path

import torch

from .train_v3 import (ROOT, MultiDomainCorpus, KinesisJEPAv3, NUM_DOMAINS,
                       evaluate_v3_per_domain, run_training_stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24, help="updates per epoch")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--val", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "jepa_lab/checkpoints/v3_candidate.pt")
    args = parser.parse_args()
    if min(args.steps, args.batch, args.threads) < 1 or args.val < 12:
        parser.error("positive sizes and at least 12 validation windows required")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = torch.device(args.device)
    corpus = MultiDomainCorpus()
    counts = {}
    for d in range(7):
        train, val = corpus.train_arr_by_dom[d], corpus.val_arr_by_dom[d]
        if set(train[:, 1]) & set(val[:, 1]) or len(val) < 12:
            raise RuntimeError(f"Invalid episode split for domain {d}")
        rows = train[-1:]
        test = corpus.gather_batch(rows, torch.device("cpu"))
        assert not test["act_next_valid"][0, -1]
        counts[corpus.id_to_domain[d]] = dict(train=len(train), val=len(val))
    print("Window counts", counts, flush=True)
    config = dict(num_domains=NUM_DOMAINS, latent_dim=384, fiber_rank=24, default_domain_id=6)
    model = KinesisJEPAv3(corpus.domain_stats, **config).to(device)

    def evaluate():
        torch.manual_seed(71)
        scores = evaluate_v3_per_domain(model, corpus, device, args.val)
        if len(scores["per_domain"]) != 7:
            raise RuntimeError("Incomplete evaluation")
        print(scores["real_robot_avg"], scores["sim_avg"], flush=True)
        return scores

    report = dict(config=config, windows=counts, frames=len(corpus.all_vis),
                  args={**vars(args), "output": args.output.name}, seed=42, initial=evaluate(), stages=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name, epochs, weights, lr, wa, seed in [
        ("balanced", 4, [.16,.12,.10,.14,.24,.10,.14], .0006, .8, 42),
        ("adapt", 2, [.10,.06,.05,.09,.42,.06,.22], .00015, 1.4, 43),
    ]:
        info = run_training_stage(model, corpus, device, name, dict(enumerate(weights)),
                                  epochs, args.steps, args.batch, lr, wa, 1.1, 1.3, .7, .25, seed=seed)
        if not math.isfinite(info["final_loss"]):
            raise RuntimeError("Nonfinite training loss")
        scores = evaluate()
        report["stages"].append(dict(training=info, evaluation=scores))
        blob = dict(version="v3", config=config, stage=name, model_key=model.model_key,
                    domain_stats=corpus.domain_stats, state_dict=model.state_dict(),
                    eval_offline=scores, train_info=info)
        tmp = args.output.with_suffix(".tmp.pt")
        torch.save(blob, tmp)
        tmp.replace(args.output)
        output = ROOT / "benchmarks/results" / (args.output.stem + ".json")
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print("Saved", output, flush=True)


if __name__ == "__main__":
    main()
