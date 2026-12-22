"""Built-in execution skills, registered independently for every runtime."""
from . import devices, manipulation, motion, push
from .engine import Skill, SkillEngine


def default_engine():
    engine = SkillEngine()
    for step in (motion.safe_setdown, motion.move_home, motion.release_gripper,
                 motion.move_to_pose, motion.execute_trajectory, motion.inspect_object):
        engine.register(step.__name__, Skill(step))
    for name in ("pick_and_place", "place_held", "place_at_pos", "evict_from_zone",
                 "pick_object", "stack_object", "pour_into"):
        engine.register(name, Skill(manipulation.manipulate,
                                    stable_ticks=1 if name in ("pick_object", "pour_into") else 4,
                                    recover=None if name == "pour_into" else manipulation.recover))
    engine.register("push_object", Skill(push.push_object, 4, push.recover, push.command))
    for handler in (devices.switch_environment, devices.quadruped_action, devices.desktop_robot_action,
                    devices.dexhand_gesture, devices.verify_workspace, devices.save_custom_skill):
        engine.register(handler.__name__, handler)
    return engine
