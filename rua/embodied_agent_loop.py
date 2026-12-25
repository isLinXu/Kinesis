"""Tool registry and closed-loop verification for model-driven embodiment."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional


class EmbodiedToolRegistry:
    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self._tools: Dict[str, Dict[str, Any]] = {
            "get_observation": {"description": "Read synchronized state for all embodiments", "args": {}},
            "get_action_spaces": {"description": "Read continuous action dimensions and limits", "args": {}},
            "step_continuous": {"description": "Execute one safe continuous action in simulation", "args": {"embodiment": "string", "action": "object"}},
            "execute_and_verify": {"description": "Execute an action, then compare the resulting state with a predicate", "args": {"embodiment": "string", "action": "object", "predicate": "object"}},
            "execute_until_verified": {"description": "Run an action in adaptive chunks and extend it until the success predicate passes or max duration is reached", "args": {"embodiment": "string", "action": "object", "predicate": "object", "duration_sec": "number", "max_duration_sec": "number", "extension_sec": "number"}},
            "verify_state": {"description": "Verify a task predicate against the current state", "args": {"predicate": "object"}},
            "reset_simulation": {"description": "Reset all simulation state", "args": {}},
        }

    def schemas(self) -> List[Dict[str, Any]]:
        return [{"name": name, **spec} for name, spec in self._tools.items()]

    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = args or {}
        if name == "get_observation":
            return {"ok": True, "observation": self.runtime.unified_control.observe()}
        if name == "get_action_spaces":
            return {"ok": True, "spaces": self.runtime.unified_control.spaces()}
        if name == "step_continuous":
            result = self.runtime.unified_control.step(str(args.get("embodiment", "microduck")), dict(args.get("action", {})))
            return {"ok": bool(result.get("ok", False)), "result": result, "observation": self.runtime.unified_control.observe()}
        if name == "execute_and_verify":
            before = self.runtime.unified_control.observe()
            embodiment = str(args.get("embodiment", "microduck"))
            result = self.runtime.unified_control.step(embodiment, dict(args.get("action", {})))
            if not result.get("ok", False):
                return {
                    "ok": False,
                    "verified": False,
                    "needs_replan": True,
                    "action_result": result,
                    "before": before,
                    "after": before,
                    "trace": [before],
                    "trace_steps": 0,
                }
            # Advance the virtual plant while checking every intermediate
            # state. A safety failure stops the action immediately.
            trace: List[Dict[str, Any]] = [before]
            safety_failure: Optional[Dict[str, Any]] = None
            steps = max(1, int(args.get("verification_steps", 10)))
            if embodiment == "microduck":
                for step_index in range(steps):
                    self.runtime.desktop_robot.step(0.02, scene_objects=self.runtime.env.objects, arm_ee_pos=self.runtime.env.ee_pos)
                    current = self.runtime.unified_control.observe()
                    trace.append(current)
                    check = self._safety_check(current)
                    if not check.get("ok", False):
                        safety_failure = {"step": step_index + 1, **check}
                        self.runtime.desktop_robot.emergency_stop()
                        break
            else:
                trace.append(self.runtime.unified_control.observe())
            after = trace[-1]
            verification = self.verify(args.get("predicate", {}))
            if safety_failure is not None:
                verification = {**verification, "ok": False, "safety_failure": safety_failure}
            return {
                "ok": bool(result.get("ok", False)) and bool(verification.get("ok", False)) and safety_failure is None,
                "action_result": result,
                "verified": verification.get("ok", False),
                "verification": verification,
                "before": before,
                "after": after,
                "trace": trace,
                "trace_steps": len(trace) - 1,
                "safety_failure": safety_failure,
                "needs_replan": not bool(verification.get("ok", False)) or safety_failure is not None,
            }
        if name == "execute_until_verified":
            embodiment = str(args.get("embodiment", "microduck"))
            action = dict(args.get("action", {}))
            predicate = dict(args.get("predicate", {}))
            chunk = max(0.02, float(args.get("duration_sec", action.get("duration", 1.0))))
            max_duration = max(chunk, float(args.get("max_duration_sec", chunk)))
            extension = max(0.02, float(args.get("extension_sec", chunk)))
            elapsed = 0.0
            trace: List[Dict[str, Any]] = []
            extensions = 0
            last_result: Dict[str, Any] = {}
            while elapsed < max_duration + 1e-9:
                action["duration"] = min(chunk, max_duration - elapsed)
                last_result = self.call("execute_and_verify", {
                    "embodiment": embodiment,
                    "action": action,
                    "predicate": predicate,
                    "verification_steps": max(1, int(round(action["duration"] / 0.02))),
                })
                trace.extend(last_result.get("trace", []))
                elapsed += float(action["duration"])
                if last_result.get("verified"):
                    return {"ok": True, "verified": True, "elapsed_sec": elapsed, "extensions": extensions, "trace": trace, "result": last_result}
                if last_result.get("safety_failure"):
                    return {"ok": False, "verified": False, "needs_replan": True, "reason": "safety_failure", "elapsed_sec": elapsed, "trace": trace, "result": last_result}
                if elapsed >= max_duration:
                    break
                extensions += 1
                chunk = min(extension, max_duration - elapsed)
            return {"ok": False, "verified": False, "needs_replan": True, "reason": "max_duration_reached", "elapsed_sec": elapsed, "extensions": extensions, "trace": trace, "result": last_result}
        if name == "verify_state":
            return self.verify(args.get("predicate", {}))
        if name == "reset_simulation":
            self.runtime.reset_all()
            return {"ok": True, "observation": self.runtime.unified_control.observe()}
        return {"ok": False, "error": "unknown_tool", "tool": name, "available": list(self._tools)}

    def verify(self, predicate: Dict[str, Any]) -> Dict[str, Any]:
        obs = self.runtime.unified_control.observe()
        checks: List[Dict[str, Any]] = []
        for key, expected in predicate.items():
            actual = obs
            for part in str(key).split("."):
                if isinstance(actual, dict):
                    # Desktop and physical adapters expose a flat state while
                    # some bridges wrap it in a `state` object. Treat that
                    # wrapper as an alias so predicates stay portable.
                    if part == "state" and part not in actual:
                        continue
                    actual = actual.get(part)
                else:
                    actual = None
            passed = actual == expected
            if isinstance(expected, dict):
                tolerance = float(expected.get("tolerance", 0.0) or 0.0)
                if "equals" in expected:
                    target = expected["equals"]
                    if tolerance:
                        try:
                            passed = abs(float(actual) - float(target)) <= tolerance
                        except (TypeError, ValueError):
                            passed = False
                    else:
                        passed = actual == target
                elif "min" in expected:
                    try:
                        passed = actual is not None and float(actual) >= float(expected["min"])
                    except (TypeError, ValueError):
                        passed = False
                elif "max" in expected:
                    try:
                        passed = actual is not None and float(actual) <= float(expected["max"])
                    except (TypeError, ValueError):
                        passed = False
            checks.append({"field": key, "expected": expected, "actual": actual, "passed": passed})
        return {"ok": all(x["passed"] for x in checks), "checks": checks, "timestamp": time.time()}

    @staticmethod
    def _safety_check(observation: Dict[str, Any]) -> Dict[str, Any]:
        duck = observation.get("microduck", {}) if isinstance(observation, dict) else {}
        state = duck.get("state", duck) if isinstance(duck, dict) else {}
        imu = state.get("imu", {}) if isinstance(state, dict) else {}
        roll = abs(float(imu.get("roll_deg", 0.0) or 0.0))
        pitch = abs(float(imu.get("pitch_deg", 0.0) or 0.0))
        estop = bool(state.get("estop", False)) if isinstance(state, dict) else False
        if estop:
            return {"ok": False, "reason": "estop"}
        if roll > 35.0 or pitch > 35.0:
            return {"ok": False, "reason": "unstable_attitude", "roll_deg": roll, "pitch_deg": pitch}
        return {"ok": True}
