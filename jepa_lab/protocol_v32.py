from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT/"jepa_lab/data/dagger_v32"
CKPT = ROOT/"jepa_lab/checkpoints/v31.pt"
MODEL = CKPT.with_name("v32.pt")
COLLECT = {11: .65, 12: 0.}
TEST = (21, 31, 41)
ARMS = ("v31", "actor", "mpc", "gated")
