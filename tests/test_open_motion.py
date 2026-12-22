"""Automated verification suite for Kinesis Open-Ended Motion Synthesis & Custom Skill Store."""

from __future__ import annotations

import asyncio
import math
import tempfile
import unittest
from pathlib import Path

from rua.agent import DualSpeedAgent
from rua.config import load_config
from rua.desktop_robots import DesktopRobotManager
from rua.dexterous_hand import DexterousHandManager
from rua.embodiment import SimTabletopAdapter
from rua.jepa import ActionConditionedJEPA
from rua.llm_bridge import OpenAICompatibleBridge
from rua.memory import EmbodiedMemory
from rua.motion_composer import CustomSkillStore, generate_shape_waypoints, sanitize_waypoints
from rua.omni_duplex import OmniDuplexEngine
from rua.quadruped_robot import UnitreeQuadrupedManager
from rua.terrains import TerrainEnvironmentManager


def _build_stack(tmp_store_path: Path):
    cfg = load_config()
    cfg.llm.mode = "local"
    cfg.omni.tts_enabled = False
    cfg.omni.server_tts_enabled = False
    env = SimTabletopAdapter()
    jepa = ActionConditionedJEPA(cfg.jepa)
    mem = EmbodiedMemory()
    llm = OpenAICompatibleBridge(cfg.llm)
    terrain = TerrainEnvironmentManager()
    dex = DexterousHandManager()
    duck = DesktopRobotManager()
    quad = UnitreeQuadrupedManager(terrain)
    agent = DualSpeedAgent(
        cfg.agent,
        env,
        jepa,
        mem,
        llm,
        dexhand=dex,
        desktop_robot=duck,
        quadruped=quad,
        terrain=terrain,
        on_env_change=lambda eid: terrain.set_environment(eid),
    )
    agent.custom_skills = CustomSkillStore(path=tmp_store_path)
    omni = OmniDuplexEngine(
        cfg.omni,
        env,
        jepa,
        agent,
        mem,
        dexhand=dex,
        desktop_robot=duck,
        quadruped=quad,
        terrain=terrain,
        on_env_change=lambda eid: terrain.set_environment(eid),
        llm=llm,
    )
    return env, jepa, agent, omni, dex, duck, quad


def _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks: int = 360, dt: float = 0.04) -> int:
    ticks = 0
    for _ in range(max_ticks):
        obs = env.get_observation()
        cmd = agent.tick(obs, dt)
        obs2 = env.step(cmd, dt)
        jepa.observe_and_learn(obs2, [cmd.dx, cmd.dy, cmd.dz, cmd.gripper_cmd])
        estop = bool(obs2["robot"].get("estop", False))
        dex.step(dt, obs2["robot"]["gripper"], arm_estop=estop)
        duck.step(dt, scene_objects=obs2["objects"], arm_ee_pos=obs2["robot"]["ee_pos"], arm_estop=estop)
        quad.step(dt, arm_estop=estop)
        ticks += 1
        if agent.active_task is None and not agent.task_queue and ticks >= 4:
            break
    return ticks


class OpenMotionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store_path = Path(self._tmp.name) / "custom_skills.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_waypoint_sanitizer_clamps_unsafe_bounds(self) -> None:
        wps = sanitize_waypoints([
            {"pos": [9.9, -9.9, -2.0], "gripper": 5.0, "tilt": 9.0, "speed": 99.0},
            {"pos": [0.1, 0.1, 0.25], "push_contact": True},
        ])
        self.assertEqual(len(wps), 2)
        self.assertLessEqual(wps[0]["pos"][0], 0.46)
        self.assertGreaterEqual(wps[0]["pos"][1], -0.26)
        self.assertGreaterEqual(wps[0]["pos"][2], 0.055)
        self.assertLessEqual(wps[0]["gripper"], 1.0)
        self.assertLessEqual(wps[0]["tilt"], 1.15)
        self.assertTrue(wps[1]["push_contact"])

    def test_draw_heart_and_wave_via_nl(self) -> None:
        env, jepa, agent, omni, dex, duck, quad = _build_stack(self.store_path)
        res = asyncio.run(omni.on_final_transcript("在空中画个爱心", source="test"))
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["skills"][0]["name"], "execute_trajectory")
        self.assertGreaterEqual(len(res["skills"][0]["args"]["waypoints"]), 12)
        ticks = _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=420)
        self.assertIsNone(agent.active_task)
        self.assertGreater(ticks, 15)

        res2 = asyncio.run(omni.on_final_transcript("机械臂挥手打招呼", source="test"))
        self.assertTrue(res2["ok"], res2)
        _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=320)
        self.assertIsNone(agent.active_task)

    def test_physical_push_object_moves_blue_cube(self) -> None:
        env, jepa, agent, omni, dex, duck, quad = _build_stack(self.store_path)
        x0 = env.objects["blue_cube"].pos[0]
        res = asyncio.run(omni.on_final_transcript("把蓝色方块往右推14厘米", source="test"))
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["skills"][0]["name"], "push_object")
        _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=360)
        x1 = env.objects["blue_cube"].pos[0]
        self.assertGreater(x1 - x0, 0.055, f"Expected real physical push displacement, got dx={x1 - x0:.4f}m")
        self.assertIsNone(env.held_object_id)

    def test_open_space_place_at_pos_and_relative_offset(self) -> None:
        env, jepa, agent, omni, dex, duck, quad = _build_stack(self.store_path)
        res = asyncio.run(omni.on_final_transcript("把红色马克杯放到桌面正中央", source="test"))
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["skills"][0]["name"], "place_at_pos")
        _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=360)
        mug = env.objects["red_mug"].pos
        err = math.hypot(mug[0] - 0.0, mug[1] - 0.02)
        self.assertLess(err, 0.075, f"Red mug not at table center: {mug}")

        res2 = asyncio.run(omni.on_final_transcript("移动到坐标 (0.18, 0.08, 0.30)", source="test"))
        self.assertTrue(res2["ok"], res2)
        _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=200)
        ee_err = math.dist(env.ee_pos, [0.18, 0.08, 0.30])
        self.assertLess(ee_err, 0.035, f"EE did not reach custom 3D pose: {env.ee_pos}")

    def test_swap_objects_and_arrange_line(self) -> None:
        env, jepa, agent, omni, dex, duck, quad = _build_stack(self.store_path)
        p_mug0 = list(env.objects["red_mug"].pos)
        p_cube0 = list(env.objects["blue_cube"].pos)
        res = asyncio.run(omni.on_final_transcript("交换红色马克杯和蓝色方块的位置", source="test"))
        self.assertTrue(res["ok"], res)
        self.assertEqual(len(res["skills"]), 3)
        _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=900)
        self.assertLess(math.hypot(env.objects["red_mug"].pos[0] - p_cube0[0], env.objects["red_mug"].pos[1] - p_cube0[1]), 0.08)
        self.assertLess(math.hypot(env.objects["blue_cube"].pos[0] - p_mug0[0], env.objects["blue_cube"].pos[1] - p_mug0[1]), 0.08)

        res_arr = asyncio.run(omni.on_final_transcript("把红色马克杯和蓝色方块排成一排", source="test"))
        self.assertTrue(res_arr["ok"], res_arr)
        self.assertEqual(len(res_arr["skills"]), 2)

    def test_mobile_paths_and_custom_dexhand(self) -> None:
        env, jepa, agent, omni, dex, duck, quad = _build_stack(self.store_path)
        # Go2 custom square path
        res_q = asyncio.run(omni.on_final_transcript("让宇树机器狗走一个正方形", source="test"))
        self.assertTrue(res_q["ok"], res_q)
        self.assertGreaterEqual(len(quad._waypoints), 4)

        # Microduck walk to object
        res_d = asyncio.run(omni.on_final_transcript("让小黄鸭走到红色杯子旁边", source="test"))
        self.assertTrue(res_d["ok"], res_d)
        self.assertEqual(duck.active_behavior, "navigate")

        # DexHand new gesture + custom 6-DOF sequence via execute_skill_program
        res_h = asyncio.run(omni.on_final_transcript("灵巧手弹钢琴波浪指", source="test"))
        self.assertTrue(res_h["ok"], res_h)
        self.assertEqual(dex.gesture, "piano_wave")

        prog_res = agent.execute_skill_program(
            [
                {
                    "name": "dexhand_gesture",
                    "args": {
                        "sequence": [
                            {"gesture": "count_1", "hold_s": 0.25},
                            {"gesture": "count_3", "hold_s": 0.25},
                            {"targets": [0.1, 0.9, 0.9, 0.1, 0.2, 0.5], "hold_s": 0.25},
                        ]
                    },
                }
            ],
            label="五指自定义序列",
        )
        self.assertTrue(prog_res["ok"])
        self.assertEqual(dex.gesture, "custom_sequence")

    def test_teach_save_and_replay_custom_skill(self) -> None:
        env, jepa, agent, omni, dex, duck, quad = _build_stack(self.store_path)
        r1 = asyncio.run(omni.on_final_transcript("机械臂挥手打招呼，同时让小黄鸭跳舞", source="test"))
        self.assertTrue(r1["ok"], r1)
        _step_until_idle(env, jepa, agent, dex, duck, quad, max_ticks=320)

        # Save last executed compound action as a named custom skill via NL
        r2 = asyncio.run(omni.on_final_transcript("把刚才的动作保存为 迎宾舞", source="test"))
        self.assertTrue(r2["ok"], r2)
        saved = agent.custom_skills.get("迎宾舞")
        self.assertIsNotNone(saved)

        # Replay directly by speaking the newly taught skill name!
        r3 = asyncio.run(omni.on_final_transcript("表演迎宾舞", source="test"))
        self.assertTrue(r3["ok"], r3)
        self.assertGreaterEqual(len(r3["skills"]), 2)
        self.assertTrue(agent.custom_skills.delete("迎宾舞"))
        self.assertIsNone(agent.custom_skills.get("迎宾舞"))


if __name__ == "__main__":
    unittest.main()
