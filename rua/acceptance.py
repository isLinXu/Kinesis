"""Camera/arm alignment trial. This module has no transport, driver or motion authority."""
from collections import deque
from copy import deepcopy
import math
import time


class VisualTrial:
    """Collect ten stationary pairs, then suggest bounded planar corrections at fixed Z."""
    def __init__(self, target, peer, session, *, now=None):
        self.target = target
        self.peer = peer
        self.session = session
        self.phase = "stationary"
        self.reason = ""
        self.start = self.last = time.monotonic() if now is None else now
        self.initial = self.camera = self.goal = self.previous = None
        self.seq = -1
        self.count = self.stable = self.stalled = 0
        self.worst_mm = self.travel = 0.
        self.relocks = self.waiting = 0
        self.trace = deque(maxlen=400)

    def stop(self, reason):
        if self.phase not in ("blocked", "aligned"):
            self.phase, self.reason = "blocked", reason
        return (0., 0.)

    def check(self, session, now):
        if not session or session != self.session:
            self.stop("session_changed")
        elif now < self.last or now-self.last > .25:
            self.stop("camera_timeout")
        elif now-self.start > 30 or len(self.trace) >= 399:
            self.stop("trial_limit")

    def update(self, frame, tcp, session, now=None):
        now = time.monotonic() if now is None else now
        self.check(session, now)
        if self.phase in ("blocked", "aligned"):
            return (0., 0.)
        cal = frame.get("calibration", {})
        seq = frame.get("seq")
        if self.peer not in ("hil", "physical_declared") or not cal:
            return self.stop("unqualified_source")
        if self.peer == "physical_declared" and (cal.get("origin") != "captured"
                                                or frame.get("mode") not in ("opencv", "realsense")):
            return self.stop("unqualified_source")
        if (not frame.get("fresh") or frame.get("clock") != "camera_read"
                or frame.get("arm_source") != "franka_feedback"
                or type(seq) is not int or seq <= self.seq
                or frame.get("age_ms") is None or frame.get("skew_ms") is None
                or not 0 <= frame["age_ms"] <= 150 or not 0 <= frame["skew_ms"] <= 60):
            return self.stop("unpaired_or_stale")
        tool, camera = frame.get("tool_xy"), frame.get("camera_xyz")
        goal, sample = frame.get("objects", {}).get(self.target), frame.get("capture_tcp")
        if any(p is None or len(p) != n or not all(map(math.isfinite, p))
               for p, n in ((tool, 2), (camera, 3), (sample, 3), (tcp, 3))):
            return self.stop("missing_evidence")
        if goal is None and self.target not in frame.get("candidates", ()):
            return self.stop("missing_evidence")
        if self.initial is None and goal is None:
            return self.stop("unstable_initial_target")
        if self.initial is None:
            self.initial, self.camera, self.goal = list(sample), list(camera), list(goal)
        mismatch = math.dist(tool, sample[:2])
        self.worst_mm = max(self.worst_mm, mismatch*1000)
        if mismatch > .005 or math.dist(tcp, sample) > .003:
            return self.stop("tool_disagreement")
        if math.dist(camera, self.camera) > .012 or frame.get("error_mm") is None or not 0 <= frame["error_mm"] <= 4:
            return self.stop("calibration_drift")
        if goal is None:
            if self.phase != "tracking" or self.waiting >= 4 or (not self.waiting and self.relocks >= 2):
                return self.stop("unstable_target")
            if not self.waiting:
                self.relocks += 1
            self.waiting += 1
            self.stable = self.stalled = 0
            self.seq, self.last = seq, now
            self.trace.append(dict(phase="reacquiring", seq=seq, delta_xy=[0., 0.], error_mm=None))
            return (0., 0.)
        self.waiting = 0
        if len(goal) != 2 or not all(map(math.isfinite, goal)):
            return self.stop("invalid_target")
        if (abs(sample[2]-self.initial[2]) > .002 or not .22 <= sample[2] <= .40
                or math.dist(sample, self.initial) > .065 or math.dist(goal, self.initial[:2]) > .06
                or math.dist(goal, self.goal) > .020):
            return self.stop("trial_envelope")
        if self.previous:
            self.travel += math.dist(self.previous, sample)
        if self.travel > .10:
            return self.stop("travel_limit")
        error = math.dist(tool, goal)
        delta = (0., 0.)
        if self.phase == "stationary":
            if math.dist(sample, self.initial) > .002 or math.dist(goal, self.goal) > .002:
                return self.stop("not_stationary")
            self.count += 1
            if self.count >= 10:
                self.phase = "tracking"
        else:
            self.stable = self.stable+1 if error <= .003 and math.dist(sample[:2], goal) <= .005 else 0
            if self.stable >= 5:
                self.phase = "aligned"
            elif not self.stable:
                gain = min(.35, .002/error if error else 0., .04*(now-self.last)/max(error, 1e-8))
                delta = tuple(round((g-t)*gain, 5) for g, t in zip(goal, tool))
                self.stalled = self.stalled+1 if math.dist(self.previous, sample) < .00015 else 0
                if self.stalled >= 12:
                    return self.stop("no_progress")
        self.seq, self.last, self.previous = seq, now, list(sample)
        self.trace.append(dict(seq=seq, phase=self.phase, tcp=list(sample), tool=list(tool), goal=list(goal),
                               error_mm=round(error*1000, 3), delta_xy=list(delta), skew_ms=frame["skew_ms"]))
        return delta

    def report(self, full=False):
        out = dict(phase=self.phase, reason=self.reason, peer=self.peer, target=self.target,
                   relocks=self.relocks, stationary_frames=self.count, aligned_frames=self.stable, samples=len(self.trace),
                   worst_tool_error_mm=round(self.worst_mm, 3), travel_mm=round(self.travel*1000, 3),
                   last=deepcopy(self.trace[-1]) if self.trace else None,
                   suggested_xy=list(self.trace[-1]["delta_xy"]) if self.trace and self.phase == "tracking" else [0., 0.],
                   motion_authorized=False, physical_acceptance=False)
        if full:
            out["trace"] = deepcopy(list(self.trace))
        return out
