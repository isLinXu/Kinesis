"""Post-loss RGB search, independent of the simulator and disturbance schedule."""
import numpy as np
from .spatial_v36 import candidates, noun
from .v37 import DynamicServo


def choose(points,guess,goal,others):
    feasible = []
    for confidence,x in points:
        distance = np.linalg.norm(x[:2]-guess[:2])
        if confidence<.3 or distance>.16 or np.linalg.norm(x[:2]-goal[:2])<.065:
            continue
        if any(np.linalg.norm(x-y)<.045 for y in others):
            continue
        feasible.append((distance-.035*confidence,x))
    return min(feasible,key=lambda p:p[0])[1] if feasible else None


class SearchServo(DynamicServo):
    def __init__(self,*args):
        super().__init__(*args)
        self.last_loss = None
        self.counts["pickup_search"] = 0
        self.counts["pickup_match"] = 0

    def control(self,p,images,dual):
        j = self.slot
        phase = self.phase
        seek = self.last_loss
        if (seek is not None and j==seek[0] and phase=="retry" and self.age==7
                and images is not None):
            self.last_loss = None
            origin = self.initial[j]
            self.counts["pickup_search"] += 1
            matches = candidates(self.predictor.maps(images),noun(self.names[j]),
                                 self.cams,origin["center"][2])
            point = choose(matches,seek[1],origin["dest"],
                           [v["center"] for i,v in enumerate(self.initial) if i!=j])
            if point is not None:
                shift = point-origin["center"]
                self.initial[j] = dict(origin,center=point,grasp=origin["grasp"]+shift)
                self.pose = self.initial[j].copy()
                self.tracks[j].pos = point.copy()
                self.found[j] = point.copy()
                self.counts["pickup_match"] += 1
        action = super().control(p,images,dual)
        if (self.arm!="no_correct" and phase in ("lift","carry") and self.phase=="retry"
                and self.slot==j):
            self.last_loss = j,p[:3]-self.offset
        return action
