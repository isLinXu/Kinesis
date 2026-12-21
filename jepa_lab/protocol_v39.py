"""v3.9 uses four new paired streams plus separate hard-mining and development resets."""
from .protocol_v38 import ROOT, SUITES, TRAIN, HOLDOUT, MODEL, BANK, seed

DATA = ROOT/"jepa_lab/data/v39"
OUT = ROOT/"benchmarks/results/v39"
STARTS = OUT/"starts"
WEIGHTS = MODEL.with_name("v39.pt")
BLIND = (396,397,398,399)
MINE = (391,392)
DEV = 394
CORE = ("full","no_mpc")
ARMS = (*CORE,"ungated","no_hard","no_axis","no_recovery","delay","slip","slip_no_recovery","delay_no_mpc","slip_no_mpc")
FOCUS = {"libero_10":(0,1,2,3,4,5,6,9),"libero_goal":(0,3,7),"libero_object":(0,1,5)}


def arms(stream):
    return ARMS if stream==BLIND[0] else CORE
