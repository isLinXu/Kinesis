"""Ground a text request on the local camera frame, act, and re-render the evidence."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rua.visual_pick import experiment
from rua.real_models import RealModelHub
from rua.transition_bank import TransitionBank
from rua.episode import replay


def check():
    hub=RealModelHub()
    status=hub.load_grounding_dino()
    if status["status"]!="ready":
        raise RuntimeError(status["error"])
    weights=TransitionBank.load(ROOT/"benchmarks/results/phase8/bank.json").weights()
    p=experiment(dict(seed=876,action="preview",prompt="blue square."),hub)
    p.pop("image")
    p["prompt"]="blue square."
    if p["selection"]!=0:
        raise RuntimeError(p)
    result=experiment(dict(action="run",seed=p["seed"],selection=p["selection"],mode="calibrated"),
                      None,weights)
    p["audit"]=replay(result.pop("episode"))
    result.pop("after")
    p["trial"]=result
    if not p["audit"]["visual"]["verified"]:
        raise RuntimeError("Placement not confirmed")
    return p


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    r=check()
    with args.output.open("x") as f:
        json.dump(r,f,indent=2,allow_nan=False)
    print(r["objects"],r["audit"]["visual"])
