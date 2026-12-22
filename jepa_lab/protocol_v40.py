"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v40"
OUT = ROOT/"benchmarks/results/v40"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v40.pt")
MINE = (401,402,403,404)
DEV = 405
BLIND = tuple(range(410,416))
CORE = ("full","v39")
ARMS = (*CORE,"no_force","no_axis","no_verify","no_rl","no_recovery","no_release",
        "delay","delay_v39","slip","slip_v39","slip_no_recovery","slip_no_force")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream==BLIND[0] else CORE
