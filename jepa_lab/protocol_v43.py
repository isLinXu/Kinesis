"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v43"
OUT = ROOT/"benchmarks/results/v43"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v43.json")
MINE = (460,461,462,463)
DEV = 464
BLIND = tuple(range(470,478))
CORE = ("full","v41","v42")
ARMS = (*CORE,"physical_only","physical_recovery","physical_skills","no_physical",
        "no_benefit","no_confirmation","no_release","no_insert",
        "delay","delay_v41","delay_v42","slip","slip_v41","slip_v42","slip_no_benefit",
        "friction","friction_v41","friction_v42","friction_no_recovery")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream in BLIND[:2] else CORE
