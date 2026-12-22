"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v41"
OUT = ROOT/"benchmarks/results/v41"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v41.pt")
MINE = (420,421,422,423,424)
DEV = 425
BLIND = tuple(range(430,436))
CORE = ("full","v40","v39")
ARMS = (*CORE,"no_wrench","no_review","fixed","no_rl","no_recovery","no_release",
        "delay","delay_v40","delay_v39","slip","slip_v40","slip_v39","slip_no_recovery")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream==BLIND[0] else CORE
