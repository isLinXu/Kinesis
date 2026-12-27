"""Live LIBERO telemetry without a simulator, downloads or trained weights."""
import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from benchmarks.official import live_runner
from jepa_lab.models import KinesisJEPAv2


class LiveLiberoTests(unittest.TestCase):
    def test_strict_policy_emits_steps_and_saves_replay(self):
        task = SimpleNamespace(language="pick up the mug", problem_folder="test",
                               init_states_file="init", bddl_file="task.bddl")
        suite = Mock()
        suite.get_task.return_value = task
        libero = Mock()
        libero.benchmark.get_benchmark_dict.return_value = {"libero_goal": lambda: suite}
        images = np.zeros((8, 8, 3), dtype=np.uint8)
        obs = dict(agentview_image=images, robot0_eye_in_hand_image=images,
                   robot0_eef_pos=np.zeros(3), robot0_eef_quat=np.array([0., 0., 0., 1.]))
        env = Mock()
        env.set_init_state.return_value = obs
        env.step.return_value = obs, 0., False, {}
        env.check_success.side_effect = [False, True]
        modules = {"libero.libero": libero, "libero.libero.envs": SimpleNamespace(
            OffScreenRenderEnv=lambda **kwargs: env)}
        stats = dict(action_min=-torch.ones(7), action_max=torch.ones(7),
                     proprio_min=-torch.ones(9), proprio_max=torch.ones(9))

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        libero.get_libero_path.return_value = tmp.name
        (root / task.problem_folder).mkdir()
        torch.save([0], root / task.problem_folder / task.init_states_file)
        checkpoint = root / "jepa_lab" / "checkpoints" / "kinesis_jepa_v2.pt"
        checkpoint.parent.mkdir(parents=True)
        model = KinesisJEPAv2(stats, num_tasks=16)
        torch.save(dict(stats=stats, state_dict=model.state_dict()), checkpoint)
        with (
            patch.dict(sys.modules, modules),
            patch.object(live_runner, "_ensure_libero_config"),
            patch.object(live_runner, "ROOT", root),
            patch.object(live_runner, "TRAJ_DIR", root),
            patch.object(live_runner, "emit") as emit,
            patch.object(live_runner, "time", wraps=time) as clock,
            patch("jepa_lab.dataset.get_device", return_value="cpu"),
            patch("jepa_lab.dataset.FrozenDINOv2SpatialEncoder") as visual,
            patch("jepa_lab.dataset.FrozenGroundedTextEncoder") as text,
        ):
            text.return_value.encode_texts.return_value = np.zeros((1, 768), dtype=np.float32)
            visual.return_value.encode_dual_single.return_value = np.ones(896, dtype=np.float32)
            clock.perf_counter.side_effect = [0., 1., 1.006, 2., 2.002, 3.]
            summary = live_runner.run_live_libero("libero_goal:0", 0, 8, 1, 0)
            replay = json.loads((root / f"{summary['key']}.json").read_text(encoding="utf-8"))

        self.assertTrue(summary["success"])
        self.assertFalse(summary["privileged_sim_state_used"])
        self.assertEqual(summary["mean_jepa_ms"], 4.)
        self.assertEqual([s["jepa_plan_ms"] for s in replay["steps"]], [6., 2.])
        self.assertEqual([s["jepa_pred"] for s in replay["steps"]], [[], []])
        self.assertEqual([c.args[0]["type"] for c in emit.call_args_list],
                         ["bench_start", "bench_step", "bench_step", "bench_done"])
        env.close.assert_called_once()
