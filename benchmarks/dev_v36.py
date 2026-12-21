"""Development-only spatial diagnostic on the eight held-out instructions."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import cv2
from jepa_lab.protocol_v36 import MODEL, BANK, HOLDOUT, DEV
from jepa_lab.v36 import Predictor, LearnedServo, unpack
from benchmarks.run_v35 import scene, views, settle, measure, geometry, _parse_bddl_subgoals, Grounder
from benchmarks.edge_v35 import safe_register, spatial_v34, v34


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    spatial_v34.register = v34.register = safe_register
    predictor = Predictor(MODEL)
    bank = unpack(torch.load(BANK,weights_only=True))
    detector = Grounder()
    for suite,tasks in HOLDOUT.items():
        for t in tasks:
            env,states,prompt = scene(suite,t)
            try:
                env.seed(36000+DEV)
                env.reset()
                env.set_init_state(states[DEV])
                settle(env)
                ims = views(env,"full",None)
                policy = LearnedServo(bank,prompt,"full",None,detector,predictor)
                policy.start_views(ims)
                labels = [geometry(env,g) for g in _parse_bddl_subgoals(env)]
                print("dev",prompt,measure(policy.tracks,labels),[(p["center"].round(3),g["center"].round(3),
                      p["dest"].round(3),g["dest"].round(3)) for p,g in zip(policy.initial,labels)])
            finally:
                env.close()
