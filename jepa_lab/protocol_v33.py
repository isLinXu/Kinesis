import hashlib
from .protocol_v32 import ROOT, CKPT, TEST

LOG = ROOT/"jepa_lab/data/dagger_v33"
BETA = {1:.75, 2:.25}
ARMS = ("direct","fixed","no_recovery","adaptive")


def starts(rnd,spec):
    return [15+rnd,17+rnd] if spec=="libero_goal:0" else [15+rnd]


def checkpoint(rnd):
    return CKPT.with_name("v33_round1.pt" if rnd==1 else "v33.pt")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
