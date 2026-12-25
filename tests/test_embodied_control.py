import unittest

from rua.embodied_agent_loop import EmbodiedToolRegistry
from rua.system012 import ContinuousExecutor, JointSafety


class _Desktop:
    JOINT_NAMES = ["j0", "j1"]
    JOINT_LIMITS = [(-1.0, 1.0), (-1.0, 1.0)]

    def __init__(self):
        self.value = 0.0
        self.estopped = False

    def step(self, _dt, **_kwargs):
        self.value += 1.0

    def emergency_stop(self):
        self.estopped = True

    def get_state(self):
        return {"state": {"yaw": self.value, "estop": self.estopped}}


class _Unified:
    def __init__(self, desktop):
        self.desktop = desktop

    def observe(self):
        return {"microduck": self.desktop.get_state()}

    def step(self, _embodiment, _action):
        return {"ok": True}


class _Runtime:
    def __init__(self):
        self.desktop_robot = _Desktop()
        self.unified_control = _Unified(self.desktop_robot)
        self.env = type("Env", (), {"objects": {}, "ee_pos": [0.0, 0.0, 0.0]})()


class EmbodiedControlTests(unittest.TestCase):
    def test_safety_projection_clips_joint_targets(self):
        executor = ContinuousExecutor("test", 2, JointSafety([-1.0, -1.0], [1.0, 1.0]))
        result = executor.validate_and_project(
            {"control_mode": "joint_position", "q_target": [2.0, -2.0]}
        )
        self.assertEqual(result["q_target"], [1.0, -1.0])
        self.assertTrue(result["safety_projected"])

    def test_adaptive_execution_extends_until_predicate(self):
        runtime = _Runtime()
        tools = EmbodiedToolRegistry(runtime)
        result = tools.call(
            "execute_until_verified",
            {
                "embodiment": "microduck",
                "action": {"action": "velocity", "vel": [0.1, 0.0, 0.0]},
                "predicate": {"microduck.state.yaw": 2.0},
                "duration_sec": 0.02,
                "max_duration_sec": 0.06,
                "extension_sec": 0.02,
            },
        )
        self.assertTrue(result["verified"])
        self.assertEqual(result["extensions"], 1)
        self.assertEqual(runtime.desktop_robot.value, 2.0)


if __name__ == "__main__":
    unittest.main()
