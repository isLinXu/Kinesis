"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v46"
OUT = ROOT/"benchmarks/results/v46"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v46.json")
MINE = (540,541,542,543,544,545,546,547)
DEV = 548
BLIND = tuple(range(550,558))
CORE = ("full","v41","v42","v43","v44","v45","combo")
ARMS = (*CORE,"physical_only","no_recovery","no_review","no_physical",
        "no_risk","no_support","no_bottle","no_book","no_override","no_insert",
        "delay","delay_v41","delay_v42","delay_v43","delay_v44","delay_v45","delay_combo","slip","slip_v41","slip_v42","slip_v43","slip_v44","slip_v45","slip_combo","slip_no_risk","slip_no_override",
        "friction","friction_v41","friction_v42","friction_v43","friction_v44","friction_v45","friction_combo","friction_no_recovery")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream in BLIND[:2] else CORE

NATURAL = tuple(range(560,600))
TARGETS = (("libero_spatial",0),("libero_goal",1),("libero_goal",4),("libero_spatial",5))
