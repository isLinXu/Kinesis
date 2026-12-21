"""Predeclared LIBERO split. Previous JEPA evaluations used 3, 9, 21, 31 and 41."""
from .protocol_v32 import ROOT, CKPT

TRAIN = tuple(i for i in range(30) if i not in (3,9,21))
DEV = (30,32,33)
BLIND = (34,43,48)
ARMS = ("coarse","no_retry","no_settle","no_visual_gate","full")
DATA = ROOT/"jepa_lab/data/v34_rgb.pt"
BANK = CKPT.with_name("v34.pt")
OUT = ROOT/"benchmarks/results/v34"
SIZE = 256
SETTLE = 10
