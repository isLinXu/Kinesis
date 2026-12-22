"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v44"
OUT = ROOT/"benchmarks/results/v44"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v44.json")
MINE = (480,481,482,483,484,485)
DEV = 486
BLIND = tuple(range(490,498))
CORE = ("full","v41","v42","v43")
ARMS = (*CORE,"physical_only","physical_recovery","physical_skills","no_physical",
        "no_benefit","no_lift","no_progressive","legacy_release","no_release","no_insert",
        "delay","delay_v41","delay_v42","delay_v43","slip","slip_v41","slip_v42","slip_v43","slip_no_benefit",
        "friction","friction_v41","friction_v42","friction_v43","friction_no_recovery")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream in BLIND[:2] else CORE
