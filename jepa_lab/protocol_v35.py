"""Shared design for the 40-task open-prompt trial."""
from .protocol_v34 import ROOT, CKPT

SUITES = ("libero_spatial","libero_object","libero_goal","libero_10")
HOLDOUT = dict(zip(SUITES,((3,6),(7,8),(6,8),(7,8))))
TRAIN = (0,1,2,4,5,6,7,8,10,12,14,16)
DEV = 20
BLIND = (37,46)
ARMS = ("full","single","no_open","no_track","no_verify","visual_noise","delay")
FOLDER = ROOT/"jepa_lab/data/v35"
BANK = CKPT.with_name("v35.pt")
OUT = ROOT/"benchmarks/results/v35"
VIEWS = ("agentview","birdview")
