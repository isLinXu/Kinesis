"""New official starts unused in previous JEPA experiments."""
from .protocol_v36 import ROOT, BANK, MODEL, SUITES, HOLDOUT

BLIND = (40,45)
ROUNDS = ((0,4),(1,5))
DEV = 23
TASKS = {"libero_10":(0,1,2,3,4,5,6,9), "libero_spatial":(0,5,8,9),
         "libero_object":(0,1,3,5), "libero_goal":(1,2,4,9)}
ARMS = ("full","v36","no_pose","no_support","no_plan","no_correct","delay","slip","slip_no_correct")
DATA = ROOT/"jepa_lab/data/v37"
OUT = ROOT/"benchmarks/results/v37"


def checkpoint(round_id):
    return MODEL.with_name(f"v37_r{round_id}.pt")
