"""Exploratory basket recovery variant. No access to the failure injection."""
import numpy as np
from .fusion_v36 import FusionServo


class RecoveryServo(FusionServo):
    def start_views(self,images):
        super().start_views(images)
        for j in self.movable:
            if self.labels[j]=="cream cheese":
                self.initial[j]["grasp"] = self.initial[j]["center"] + [0.,0.,.002]
        self.pose = self.initial[0].copy()
        self.residual = {}

    def control(self,p,images,dual):
        if self.phase=="close" and self.age==10:
            self.residual[self.slot] = p[:3]-self.pose["grasp"]
        return super().control(p,images,dual)

    def relocalize(self,rgb):
        if self.phase!="retry" or self.slot not in self.movable:
            return super().relocalize(rgb)
        j = self.slot
        origin = self.initial[j]
        # Prefer the initial calibrated pose after an empty pickup unless
        # the object is observed to have translated by more than 15 mm.
        shift = self.relocated.get(j,origin["center"])-origin["center"]
        shift[2] = 0.
        if np.linalg.norm(shift)<.015:
            shift[:] = 0.
        for k in ("center","grasp"):
            self.pose[k] = origin[k]+shift
        # Correct positioning residuals only after repeated misses.
        if self.attempts>1 and j in self.residual:
            err = np.clip(self.residual[j],[-.02,-.007,0.],[.02,.007,.006])
            self.pose["grasp"] -= err
        self.counts["adjusted"] += 1
