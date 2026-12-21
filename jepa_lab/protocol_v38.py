"""Independent random streams for new BDDL resets, no official test state reuse."""
from .protocol_v37 import ROOT, SUITES, HOLDOUT, BANK, MODEL

DATA = ROOT/"jepa_lab/data/v38"
OUT = ROOT/"benchmarks/results/v38"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v38.pt")
TRAIN = {"libero_10":(0,1,2,3,4,5,6,9),"libero_goal":(0,1,2,3,4,7,9),
         "libero_object":(0,1,3,5),"libero_spatial":(0,5,8)}
STREAMS = (381,382,383)
BLIND = (388,389)
DEV = 385
ARMS = ("full","v37","no_guard","no_verifier","no_mpc","no_budget","no_skill",
        "delay","slip","slip_no_guard")


def seed(stream,suite,tid):
    return stream*100000+1000*SUITES.index(suite)+50*tid
