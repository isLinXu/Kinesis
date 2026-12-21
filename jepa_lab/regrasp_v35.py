"""Optional recovery during the lift, driven only by finger telemetry."""
from .placement_v35 import PlacementServo


class RegraspServo(PlacementServo):
    def act(self,p,rgb=None,dual=None):
        width = abs(float(p[7]-p[8]))
        if self.phase=="lift" and len(self.initial)>1:
            if self.age==0:
                self.min_width = width
            self.min_width = min(width,self.min_width)
            # The fingers should still be closing. A large unexpected opening
            # after the grasp calls for clearance and visual reacquisition.
            if self.age>=2 and width-self.min_width>.012 and self.retry():
                self.opening_events = getattr(self,"opening_events",0)+1
        return super().act(p,rgb,dual)
