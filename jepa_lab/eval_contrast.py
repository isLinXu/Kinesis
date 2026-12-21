"""Paired discrimination of recorded vs shifted actions at the trained horizons."""
import json

import numpy as np
import torch
import torch.nn.functional as F

from .train_v3 import ROOT, MultiDomainCorpus, KinesisJEPAv3


def summarize(blocks):
    actual, shifted, preferred, state_preferred = torch.cat(blocks).unbind(1)
    return dict(n=len(actual), recorded_cos=actual.mean().item(), shifted_cos=shifted.mean().item(),
                displacement_win_rate=preferred.mean().item(), state_win_rate=state_preferred.mean().item())


@torch.no_grad()
def measure(model, corpus):
    horizons = {1: "k1", 4: "k4", 16: "f"}
    all_rows = {h: [] for h in horizons}
    domains = {}
    for d, rows in corpus.val_arr_by_dom.items():
        wrong = np.roll(rows, len(rows)//2, axis=0)
        blocks = {h: [] for h in horizons}
        for start in range(0, len(rows), 128):
            b = corpus.gather_batch(rows[start:start+128], "cpu")
            other = corpus.gather_batch(wrong[start:start+128], "cpu")
            ids = b["domain_id"]
            z = model.encode(b["vis_t"], b["pro_t"], ids)
            z0 = model.encode_target(b["vis_t"], b["pro_t"], ids)
            def rollout(batch):
                actions = model.norm_action(batch["act_seq"], ids)
                return model.rollout_latent(z, actions, ids, b["dt"])
            recorded, shifted = rollout(b), rollout(other)
            for h, key in horizons.items():
                target = model.encode_target(b["vis_"+key], b["pro_"+key], ids)
                pos, neg = recorded[h-1], shifted[h-1]
                a = F.cosine_similarity(pos-z, target-z0)
                c = F.cosine_similarity(neg-z, target-z0)
                # Keep all windows across models, including ties and near-stationary cases.
                state_win = F.cosine_similarity(pos, target) > F.cosine_similarity(neg, target)
                blocks[h].append(torch.stack([a, c, (a > c).float(), state_win.float()], 1))
        domains[corpus.id_to_domain[d]] = {h: summarize(v) for h, v in blocks.items()}
        for h in horizons:
            all_rows[h].extend(blocks[h])
    return dict(overall={h: summarize(v) for h, v in all_rows.items()}, domains=domains)


def main():
    torch.set_num_threads(2)
    corpus = MultiDomainCorpus()
    report = {}
    for name in ("candidate", "contrast", "control"):
        path = ROOT / "jepa_lab/checkpoints" / f"v3_{name}.pt"
        blob = torch.load(path, map_location="cpu", weights_only=True)
        model = KinesisJEPAv3(blob["domain_stats"], **blob["config"])
        model.load_state_dict(blob["state_dict"])
        report[name] = measure(model.eval(), corpus)
        print(name, report[name]["overall"], flush=True)
    out = ROOT / "benchmarks/results/v3_discrimination.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
