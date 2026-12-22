"""Per-agent skill lifecycle. Device I/O and the final safety filter stay outside motion handlers."""
from dataclasses import dataclass
from typing import Callable, Optional

from ..verification import Verdict, evidence, goal_for, unknown, verify


@dataclass(frozen=True)
class Skill:
    step: Callable
    stable_ticks: int = 1
    recover: Optional[Callable] = None
    command: Optional[Callable] = None
    predicate: Callable = verify


class SkillEngine:
    def __init__(self):
        self.arm = {}
        self.immediate = {}

    def register(self, name, handler):
        if not name or name in self.arm or name in self.immediate:
            raise ValueError(f"Invalid or duplicate skill: {name}")
        if isinstance(handler, Skill):
            if (type(handler.stable_ticks) is not int or handler.stable_ticks < 1
                    or not callable(handler.step) or not callable(handler.predicate)
                    or any(h is not None and not callable(h) for h in (handler.recover, handler.command))):
                raise ValueError("Invalid skill lifecycle")
            self.arm[name] = handler
        elif callable(handler):
            self.immediate[name] = handler
        else:
            raise TypeError("Expected a Skill or an immediate handler")

    def catalog(self):
        return {**{name: dict(mode="arm", stable_ticks=h.stable_ticks,
                              recovery=h.recover is not None, controller="servo" if h.command else "mpc")
                   for name, h in self.arm.items()},
                **{name: dict(mode="immediate") for name in self.immediate}}

    def dispatch(self, agent, task):
        if agent.motion_blocked:
            return False, "设备保持中"
        handler = self.immediate.get(task.name)
        if handler is None:
            return False, f"未注册的即时技能 {task.name}"
        return handler(agent, task)

    def advance(self, agent, task, obs, dt):
        if task.name not in self.arm:
            task.failure_reason = "UNREGISTERED_SKILL"
            return "failed"
        if task.verify_ticks:
            return "done"
        task.phase_timer += dt
        status = self.arm[task.name].step(agent, task, obs, dt)
        if status not in ("running", "done", "failed", "evicted_preempt"):
            task.failure_reason = "INVALID_SKILL_STATUS"
            return "failed"
        return status

    def command(self, task, obs, dt):
        command = self.arm[task.name].command
        return command(task, obs, dt) if command else None

    def assess(self, task, obs):
        handler = self.arm[task.name]
        goal = goal_for(task)
        sample = evidence(goal, obs)
        verdict = handler.predicate(goal, sample)
        if not isinstance(verdict, Verdict) or verdict.status not in ("PASS", "FAIL", "UNKNOWN"):
            verdict = unknown("INVALID_SKILL_VERDICT")
        task.verify_ticks += 1
        task.stable_ticks = task.stable_ticks + 1 if verdict.status == "PASS" else 0
        waiting = ((verdict.status == "UNKNOWN" and task.verify_ticks < 10)
                   or 0 < task.stable_ticks < handler.stable_ticks)
        return goal, sample, verdict, waiting

    def recover(self, agent, task, sample, detail):
        handler = self.arm[task.name].recover
        if not handler or not handler(agent, task, sample, detail):
            return False
        task.phase_timer = 0.
        task.verify_attempts += 1
        task.verify_ticks = task.stable_ticks = 0
        agent.on_recovery(task, "VERIFY_RETRY", task.verify_attempts)
        agent.verification_stats["recoveries"] += 1
        agent.verification_stats["last_status"] = "VERIFY_FAIL_RECOVERING"
        agent.memory.record_event("reflection", f"恢复 {task.name}：{detail}", agent.env.sim_time)
        agent.emit_voice("未达到目标，正在纠偏。", "VERIFY-RECOVER")
        return True
