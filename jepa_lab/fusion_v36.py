"""Candidate integrating learned visual servo, target-aware placement and reacquisition."""
import numpy as np

from .spatial_v36 import candidates, noun
from .v36 import LearnedServo


def pick_peak(options, source, dest, others, memory=None):
    """Reject an ambiguous instance or a box already at the destination."""
    best, merit = None, -np.inf
    for score,point in options:
        distance = np.linalg.norm(point[:2]-source[:2])
        if score < .42 or distance > .27 or np.linalg.norm(point[:2]-dest[:2]) < .085:
            continue
        if any(np.linalg.norm(point[:2]-x[:2]) < distance+.015 for x in others):
            continue
        # Require external corroboration for a distant match.
        if distance>.08 and (memory is None or np.linalg.norm(point[:2]-memory[:2])>.055):
            continue
        rank = score - 1.5*distance
        if rank>merit:
            best,merit = point,rank
    return best


def spread(index, targets, slot):
    """Compensate the inherited two-bin offset, keeping separation on a shared support."""
    common = [i for i,t in enumerate(targets) if np.linalg.norm(t[:2]-targets[index][:2])<.06]
    natural = -.032 if slot==0 else .032
    if len(common)==2:
        desired = -.032 if index==common[0] else .032
    else:
        desired = 0.
    return desired-natural


class FusionServo(LearnedServo):
    def start_views(self,images):
        super().start_views(images)
        self.labels = [noun(n) for n in self.names]
        self.movable = [i for i,v in enumerate(self.views) if v[0]["op"] in ("on","in")]
        self.relocated = {}
        self.repaired = set()
        self.counts.update(reacquired=0,adjusted=0,braked=0,verified=0,redo=0,
                           empty_carry=0,goal_fused=0)
        # Ground container phrases independently of the retrieved source slot.
        if not self.known:
            target = next((n for n in ("basket","plate","black bowl")
                           if self.language.endswith("the "+n.replace("black ",""))),None)
            if target in self.planes:
                peaks = candidates(self.predictor.maps(images),target,self.cams,self.planes[target])
                for j in self.movable:
                    dest = self.initial[j]["dest"]
                    if peaks and peaks[0][0]>.55 and np.linalg.norm(peaks[0][1][:2]-dest[:2])<.045:
                        delta = peaks[0][1][:2]-dest[:2]
                        dest = dest.copy()
                        dest[:2] += .25*np.clip(delta,-.02,.02)
                        self.initial[j]["dest"] = dest
                        self.counts["goal_fused"] += 1
        for j in self.movable:
            pose = self.initial[j]
            name = self.labels[j]
            # Geometry priors by category, including compositions without a fitted slot.
            if name=="chocolate pudding" and len(self.initial)>1:
                pose["grasp"] = pose["center"] + [0.,0.,.004]
            if name=="moka pot":
                pose["grasp"] = pose["center"] + [0.,.022,.012]
            if name=="cream cheese" and pose["center"][2]<.50 and len(self.initial)>1:
                pose["grasp"] = pose["center"] + [-.012,0.,.002]
            if "mug" in name and "microwave" in self.language:
                pose["grasp"] = pose["center"] + [0.,-.036,.048]
        self.pose = self.initial[0].copy()

    def locate(self,images,j):
        name = self.labels[j]
        pose = self.initial[j]
        if name not in self.planes:
            return None
        heat = self.predictor.maps(images)
        options = candidates(heat,name,self.cams,self.planes[name])
        others = [self.initial[k]["center"] for k in self.movable
                  if k!=j and self.labels[k]==name]
        return pick_peak(options,pose["center"],pose["dest"],others,self.tracks[j].pos)

    def reacquire(self,images):
        super().reacquire(images)
        j = self.slot
        if self.phase not in ("retry","retract") or j not in self.movable:
            return
        point = self.locate(images,j)
        self.counts["verified"] += 1
        self.relocated.pop(j,None)
        if point is not None:
            self.relocated[j] = point.copy()
            self.found[j] = point.copy()
            self.counts["reacquired"] += 1

    def relocalize(self,rgb):
        j = self.slot
        super().relocalize(rgb)
        if j not in self.movable or self.phase!="retry":
            return
        pose = self.initial[j]
        if j in self.relocated:
            shift = self.relocated[j]-pose["center"]
            shift[2] = 0.
            for key in ("center","grasp"):
                self.pose[key] = pose[key]+shift
        sign = -1 if self.attempts==1 else 1
        self.pose["grasp"] = self.pose["grasp"] + [.009*sign,0.,-.004]
        self.counts["adjusted"] += 1

    def control(self,p,images,dual):
        phase,j = self.phase,self.slot
        multi = len(self.initial)>1
        name = self.labels[j]
        # Tall objects can reach carry before the inherited late lift check.
        if (phase=="carry" and self.age==3 and multi and j in self.movable
                and name!="black bowl" and "mug" not in name and abs(p[7]-p[8])<.004
                and self.step+85*(len(self.initial)-j)<450 and self.retry()):
            self.counts["empty_carry"] += 1
            dual = None
            phase = self.phase
        pose = self.pose
        dest = pose["dest"]
        shift = np.zeros(3)
        if multi and j in self.movable and phase in ("carry","place"):
            goals = [self.initial[i]["dest"] for i in self.movable]
            idx = self.movable.index(j)
            # The parent uses the absolute slot, including any switch before the objects.
            shift[0] = spread(idx,goals,j)
        if phase=="place":
            if name=="black bowl" and "basket" not in self.language:
                shift[2] = -.014
            elif name=="wine bottle":
                shift[2] = -.026
            elif name=="cream cheese" and "bowl" in self.language:
                shift[2] = -.012
        pose["dest"] = dest+shift
        try:
            act = super().control(p,images,dual)
        finally:
            pose["dest"] = dest
        if shift[2]<0 and act[2]<-.22:
            act[2] = -.22
            self.counts["braked"] += 1
        if name=="moka pot" and phase not in ("done","release","retract"):
            err = self.planner.yaw_error_from_quat_xyzw(p[3:7],np.pi/2)
            act[5] = np.clip(1.4*err,-.8,.8)
        # Repair a confirmed miss immediately, before a new subgoal can obscure it.
        if (multi and phase=="retract" and j in self.relocated and self.slot==j+1
                and j not in self.repaired and self.step+105*(len(self.initial)-j)<450):
            self.slot = j
            self.completed.discard(j)
            self.pose = self.initial[j].copy()
            self.relocated.pop(j)
            self.enter("retry")
            self.retries += 1
            self.attempts = 1
            self.counts["redo"] += 1
            self.repaired.add(j)
        return act
