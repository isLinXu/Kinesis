"""Causal pairing of control transitions and dual-view JEPA observations."""

from dataclasses import dataclass
import math
import time
from typing import Optional

import numpy as np

from .franka_kinematics import _quat_to_rot


def quaternion_xyzw(r):
    """Largest-component conversion, stable around a downward-facing (pi) wrist."""
    x, y, z = r.diagonal()
    i = int(np.argmax([x-y-z, y-x-z, z-x-y, x+y+z]))
    q = np.empty(4)
    if i == 3:
        q[:] = [r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1], 1+x+y+z]
    else:
        j, k = (i+1) % 3, (i+2) % 3
        q[i] = 1 + 2*r[i, i] - x-y-z
        q[j] = r[i, j] + r[j, i]
        q[k] = r[i, k] + r[k, i]
        q[3] = r[k, j] - r[j, k]
    return q / np.linalg.norm(q)


@dataclass(frozen=True)
class Sample:
    seq: int
    at: float
    source: str
    proprio: tuple
    action: tuple  # transition ending at this observation
    command_at: float


@dataclass(frozen=True)
class Capture:
    sample: Sample
    at: float
    clock: str
    batch: object
    stream: object


@dataclass(frozen=True)
class Pair:
    sample: Sample
    vector: np.ndarray
    actions: tuple
    intervals: tuple
    info: dict


class VisionSync:
    """One instance per continuous source. The event loop publishes immutable history."""

    MAX_AGE = 1.0
    MAX_SKEW = .080
    MAX_GAP = .250

    def __init__(self):
        self.history = ()
        self.pending = {}
        self.latest: Optional[Pair] = None
        self.latent = None
        self.hint = None
        self.mpc_dt = None
        self.model = None
        self.reason = "waiting_for_control"

    def record(self, seq, at, arm, rotation, cmd, command_at=None):
        last = self.history[-1] if self.history else None
        quat = quaternion_xyzw(rotation)
        if (last and np.dot(quat, last.proprio[3:7]) < 0) or (not last and quat[0] < 0):
            quat = -quat
        # LIBERO uses signed, opposed finger joint positions in metres.
        finger = (arm["finger_slide"] if arm["state_source"] == "simulation" and "finger_slide" in arm
                  else .04 * arm["gripper"])
        proprio = (*arm["ee_pos"], *quat.tolist(), finger, -finger)
        # OSC translation is scaled by 5 cm. Kinesis positive gripper opens.
        # Estimate the rotational increment from the two FK poses.
        rot = np.zeros(3)
        if last:
            x, y, z, w = last.proprio[3:7]
            dq = quaternion_xyzw(rotation @ _quat_to_rot(w, x, y, z).T)
            if dq[3] < 0:
                dq = -dq
            n = np.linalg.norm(dq[:3])
            if n > 1e-8:
                rot = dq[:3] * (2 * math.atan2(n, dq[3]) / n / .5)
        act = np.clip([cmd.dx/.05, cmd.dy/.05, cmd.dz/.05, *rot, -cmd.gripper_cmd], -1, 1)
        entry = Sample(seq, at, arm["state_source"], proprio, tuple(act.tolist()),
                       at if command_at is None else command_at)
        self.history = (*self.history[-95:], entry)
        if last is None:
            self.reason = "waiting_for_views"

    def capture(self, at, clock, seq=None, batch=None, stream=None):
        if seq is not None and type(seq) is not int:
            self.reason = "invalid_control_seq"
            return None
        sample = next((s for s in reversed(self.history)
                       if s.at <= at and (seq is None or s.seq == seq)), None)
        if sample is None or at - sample.at > (self.MAX_AGE if seq is not None else .125):
            self.reason = "no_matching_control"
            return None
        return Capture(sample, sample.at if seq is not None else at, clock, batch, stream)

    def pair(self, camera, capture, features, now):
        """Called under the model inference lock. Consume each view at most once."""
        if camera not in ("exo", "wrist") or capture is None:
            return None
        if now - capture.sample.at > self.MAX_AGE:
            self.reason = "expired"
            return None
        if self.latest and capture.sample.seq <= self.latest.sample.seq:
            self.reason = "out_of_order"
            return None
        self.pending[camera] = (capture, features)
        if len(self.pending) < 2:
            self.reason = "waiting_for_peer"
            return None
        a, exo = self.pending["exo"]
        b, wrist = self.pending["wrist"]
        skew = abs(a.at - b.at)
        if (a.stream != b.stream or a.batch != b.batch or skew > self.MAX_SKEW
                or (a.clock == b.clock == "rendered_control" and a.sample.seq != b.sample.seq)
                or abs(a.sample.at - b.sample.at) > self.MAX_SKEW
                or now - min(a.sample.at, b.sample.at) > self.MAX_AGE):
            self.reason = "unmatched_views"
            return None
        self.pending.clear()
        sample = max(a.sample, b.sample, key=lambda s: s.seq)
        actions = intervals = ()
        if self.latest:
            prev = self.latest.sample
            steps = [s for s in self.history if prev.seq < s.seq <= sample.seq]
            if (0 < len(steps) <= 16 and len(steps) == sample.seq - prev.seq
                    and all(0 < s.at - p.at <= self.MAX_GAP for p, s in zip([prev]+steps, steps))):
                actions = tuple(s.action for s in steps)
                intervals = tuple(s.at - p.at for p, s in zip([prev]+steps, steps))
        info = dict(seq=sample.seq, source=sample.source, view_skew_ms=round(skew*1000, 2),
                    command_to_state_ms=round(1000*(sample.at-sample.command_at), 2),
                    clocks=[a.clock, b.clock], steps=len(actions),
                    state_lag_ms=round(1000*max(a.at-a.sample.at, b.at-b.sample.at), 2))
        return Pair(sample, np.concatenate((exo, wrist)), actions, intervals, info)

    def snapshot(self):
        pair = self.latest
        age = time.monotonic() - pair.sample.at if pair else None
        return {"status": self.reason, "fresh": pair is not None and age <= self.MAX_AGE,
                "last_pair": None if pair is None else {**pair.info, "age_ms": round(age * 1000, 1)}}
