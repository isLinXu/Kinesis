"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v42"
OUT = ROOT/"benchmarks/results/v42"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v42.pt")
MINE = (440,441,442,443,444)
DEV = 445
BLIND = tuple(range(450,458))
CORE = ("full","v41","v40","v39")
ARMS = (*CORE,"no_tips","no_verify","no_volume","no_rl","ungated","no_recovery","no_release",
        "delay","delay_v41","delay_v40","delay_v39","slip","slip_v41","slip_v40","slip_v39","slip_no_recovery")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream in BLIND[:2] else CORE
