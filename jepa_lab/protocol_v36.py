"""Disjoint from v3.4, v3.5 and the paired placement study."""
from .protocol_v35 import SUITES, HOLDOUT, TRAIN, BANK, FOLDER, ROOT, CKPT

BLIND = (44, 49)
DEV = 22
ARMS = ("full", "no_space", "no_memory", "no_risk", "no_recovery",
        "occlusion", "occluded_no_memory", "delay", "v35")
OUT = ROOT/"benchmarks/results/v36"
DATA = ROOT/"jepa_lab/data/v36"
MODEL = BANK.with_name("v36.pt")
RELEASE = {"libero_spatial":(0,1,5,8), "libero_object":(0,1,3,5),
           "libero_goal":(1,2,4,9)}
