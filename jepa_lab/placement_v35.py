"""Paired control experiment. Only RGB, prompt and proprioception reach the servo."""
import numpy as np

from .v34 import Servo
from .v35 import prompts, OpenServo
from .spatial_v34 import register


def shared_scene(native, expanded, language):
    """Keep the original eight prompts intact. Extend both policies identically."""
    if language in native:
        return native[language], "native"
    scene, _ = prompts(expanded, language)
    slots = []
    for views in scene["slots"]:
        slot = views[0]
        # The expanded bank has no augmented dynamic regressor.
        slots.append(dict(slot, dynamic=slot["static"]))
    return dict(camera=scene["cameras"][0], slots=slots), (
        "extended" if language in expanded else "held_out")


class Reference(Servo):
    """Original v3.4 actions, plus the shared primitives for unsupported verbs."""
    def act(self, p, rgb=None, dual=None):
        op = self.scene["slots"][self.slot].get("op")
        if op in ("close", "turnon", "push"):
            return OpenServo.special(self, p, op)
        return super().act(p, rgb, dual)


def identity_shift(anchor, confidence, origin, others):
    """Accept a nearby source match only when no other source is closer."""
    distance = np.linalg.norm(anchor[:2]-origin[:2])
    if confidence < .82 or distance > .055 or abs(anchor[2]-origin[2]) > .025:
        return None
    if any(np.linalg.norm(anchor[:2]-c[:2]) < distance+.012 for c in others):
        return None
    return np.clip(anchor-origin, [-.04, -.04, -.008], [.04, .04, .008])


class PlacementServo(Reference):
    """Slow final descent, verify an empty pickup, and reacquire each slot."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alignments = self.returns = self.brakes = 0
        self.returned = set()

    def needs_check(self):
        return (len(self.initial)>1 and self.phase=="retract" and self.age==6)

    def need_image(self):
        return super().need_image() or self.needs_check()

    def locate(self, rgb, index):
        slot = self.scene["slots"][index]
        if slot["drawer"] or slot.get("op") in ("turnon","close","push"):
            return None
        anchor, score = register(rgb, slot["source"], self.scene["camera"])
        return identity_shift(anchor, score, self.initial[index]["center"],
                              [v["center"] for i,v in enumerate(self.initial) if i!=index])

    def relocalize(self, rgb):
        if len(self.initial)==1 or self.pose["drawer"]:
            return super().relocalize(rgb)
        shift = self.locate(rgb, self.slot)
        if shift is None:
            # Preserve the last confirmed target through occlusion.
            return
        self.alignments += 1
        original = self.initial[self.slot]
        for k in ("center","grasp"):
            self.pose[k] = original[k]+shift
        # Alternate the approach slightly after an empty grasp, not on slot entry.
        if self.attempts:
            self.pose["grasp"] = self.pose["grasp"] + np.array(
                [.005 if self.attempts==1 else -.005, 0., -.004])

    def act(self, p, rgb=None, dual=None):
        phase, slot = self.phase, self.slot
        if phase=="place":
            # The v3.4 drop height is referenced to the support. Reduce free fall
            # on exposed surfaces while retaining clearance over basket rims.
            old = self.pose["dest"]
            lower = .026 if "wine bottle" in self.language else (
                .014 if "bowl" in self.language and "basket" not in self.language else 0.)
            self.pose["dest"] = old - np.array([0.,0.,lower])
            try:
                action = super().act(p,rgb,dual)
            finally:
                self.pose["dest"] = old
            if lower and action[2] < -.22:
                action[2] = -.22
                self.brakes += 1
            return action
        check = self.needs_check()
        action = super().act(p,rgb,dual)
        if check and self.phase=="done":
            # A later placement can disturb an earlier one. Only revisit a
            # source that is visibly still present, at most once per slot.
            for i in range(slot):
                if i in self.returned or self.locate(rgb,i) is None:
                    continue
                self.returned.add(i)
                self.slot = i
                self.pose = self.initial[i].copy()
                self.attempts = 0
                self.relocalize(rgb)
                self.returns += 1
                self.enter("approach")
                break
        elif slot in self.returned and self.slot!=slot:
            # Do not replay already completed downstream slots.
            self.enter("done")
        return action
