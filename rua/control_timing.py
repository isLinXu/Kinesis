"""Rolling control-loop measurements in monotonic time."""

from collections import deque
from math import ceil


class ControlTiming:
    def __init__(self, hz: int, window: int = 250):
        self.hz = hz
        self.periods = deque(maxlen=window)
        self.work = deque(maxlen=window)
        self._previous = None

    def begin(self, now: float, hz: int) -> None:
        if hz != self.hz:
            self.hz = hz
            self.periods.clear()
            self.work.clear()
        elif self._previous is not None:
            self.periods.append(1000 * (now - self._previous))
        self._previous = now

    def finish(self, elapsed: float) -> None:
        self.work.append(1000 * elapsed)

    @staticmethod
    def _summary(samples):
        if not samples:
            return None
        ordered = sorted(samples)
        return {
            f"p{p}": round(ordered[ceil(len(ordered) * p / 100) - 1], 3)
            for p in (50, 95, 99, 100)
        }

    def snapshot(self) -> dict:
        budget = 1000 / self.hz
        return {
            "target_hz": self.hz,
            "budget_ms": round(budget, 3),
            "window": self.work.maxlen,
            "samples": len(self.work),
            "period_ms": self._summary(self.periods),
            "work_ms": self._summary(self.work),
            "work_overruns": sum(ms > budget for ms in self.work),
        }
