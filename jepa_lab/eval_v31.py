"""Counterfactual input checks on domain-4 held-out windows."""
import json
import torch
from .train_v31 import ROOT, CKPT, prepare
from .models_v3 import KinesisJEPAv3
from .v31 import ControlHeads, rollout_delta


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    blob = torch.load(CKPT / "v31.pt", map_location="cpu", weights_only=True)
    base = KinesisJEPAv3(blob["domain_stats"], **blob["config"])
    heads = ControlHeads()
    base.load_state_dict(blob["state_dict"])
    heads.load_state_dict(blob["heads"])
    base.eval()
    heads.eval()
    episodes = torch.load(ROOT / "jepa_lab/data/shards/sim_libero_human.pt", weights_only=False)["episodes"]
    x, a, y, _, dz, _, hold = prepare(base, [ep for ep in episodes if ep["split"] == "val"])
    h = heads.context(x)
    shifted = torch.roll(a, len(a)//2, 0)
    wrong_dz = rollout_delta(base, x[:, :384], shifted)
    predictions = {
        "hold": hold,
        "recorded": heads.predict(h, a, dz),
        "shifted": heads.predict(h, shifted, wrong_dz),
        "zero_latent_delta": heads.predict(h, a, torch.zeros_like(dz)),
    }
    switch = (a[..., 6] > 0).any(1) != (a[..., 6] > 0).all(1)
    report = {}
    for subset, mask in (("all", torch.ones_like(switch)), ("command_switch", switch)):
        result = {"windows": int(mask.sum())}
        if not result["windows"]:
            raise ValueError(f"Empty subset {subset}")
        for label, pred in predictions.items():
            diff = pred[mask]-y[mask]
            result[label] = dict(eef_mm=float(diff[:, :3].norm(dim=1).mean()*50),
                                 aperture_mm=float(diff[:, 3].abs().mean()*80))
        report[subset] = result
    print(report)
    (ROOT / "benchmarks/results/v31_probes.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
