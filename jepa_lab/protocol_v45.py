"""Dedicated streams for intervention learning, development and paired blind evaluation."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v45"
OUT = ROOT/"benchmarks/results/v45"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v45.json")
MINE = (500,501,502,503,504,505,506,507)
DEV = 508
BLIND = tuple(range(510,518))
CORE = ("full","v41","v42","v43","v44","combo")
ARMS = (*CORE,"physical_only","no_recovery","no_fusion","no_physical",
        "no_benefit","no_fine","no_bottle","no_book","no_release","no_insert",
        "delay","delay_v41","delay_v42","delay_v43","delay_v44","delay_combo","slip","slip_v41","slip_v42","slip_v43","slip_v44","slip_combo","slip_no_benefit",
        "friction","friction_v41","friction_v42","friction_v43","friction_v44","friction_combo","friction_no_recovery")
FOCUS = TRAIN


def arms(stream):
    return ARMS if stream in BLIND[:2] else CORE

NATURAL = tuple(range(520,540))
TARGETS = (("libero_spatial",0),("libero_spatial",5),("libero_spatial",8),
           ("libero_goal",4),("libero_goal",2),("libero_goal",9),("libero_object",3),("libero_object",5))
