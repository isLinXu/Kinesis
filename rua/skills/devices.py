"""Immediate device and workspace operations."""
import time


def switch_environment(agent, sk):
    env_id = sk.args.get("env_id", "optical_lab")
    if agent.on_env_change is not None:
        res = agent.on_env_change(env_id)
        if res.get("ok"):
            info = res["environment"]
            msg = f"切换地形至「{info['name_zh']}」"
            agent._log_slow("ENV-SWITCH", msg)
            return True, msg
        return False, f"地形切换失败：{res.get('error', '')}"
    return False, "未绑定地形环境控制器"


def quadruped_action(agent, sk):
    if agent.quadruped is None:
        return False, "未绑定 quadruped"
    res = agent.quadruped.apply_command(sk.args)
    note = res.get("note", sk.description)
    agent._log_slow("UNITREE-GO2", note)
    agent.memory.record_event("quadruped", f"多体编排·Go2：{note}", agent.env.sim_time)
    agent.parallel_tasks.append({"embodiment": "quadruped", "desc": note, "ts": round(time.time(), 2)})
    return bool(res.get("ok", True)), note


def desktop_robot_action(agent, sk):
    if agent.desktop_robot is None:
        return False, "未绑定 desktop_robot"
    res = agent.desktop_robot.apply_command(
        sk.args,
        scene_objects=agent.env.objects,
        arm_ee_pos=agent.env.ee_pos,
    )
    note = res.get("note", sk.description)
    agent._log_slow("MICRODUCK", note)
    agent.memory.record_event("desktop_robot", f"多体编排·小黄鸭：{note}", agent.env.sim_time)
    agent.parallel_tasks.append({"embodiment": "desktop", "desc": note, "ts": round(time.time(), 2)})
    return bool(res.get("ok", True)), note


def dexhand_gesture(agent, sk):
    if agent.dexhand is None:
        return False, "未绑定 dexhand"
    cmd = dict(sk.args)
    explicit_fl = cmd.get("force_limit")
    if "mount" in cmd:
        cmd["mounted_on_arm"] = bool(cmd.pop("mount"))
    res = agent.dexhand.apply_command(cmd)
    if explicit_fl is not None:
        agent.dexhand.apply_command({"force_limit": float(explicit_fl)})
    note = res.get("note") or f"灵巧手执行「{res.get('label_zh', cmd.get('gesture', 'custom'))}」"
    agent._log_slow("DEXHAND", note)
    agent.memory.record_event("dexhand", f"多体编排·灵巧手：{note}", agent.env.sim_time)
    agent.parallel_tasks.append({"embodiment": "dexhand", "desc": note, "ts": round(time.time(), 2)})
    return bool(res.get("ok", True)), note


def verify_workspace(agent, sk):
    obs = agent.observe()
    placed = [f"{o['name_zh']}@{o['zone']}" for o in obs["objects"].values() if o.get("zone")]
    note = f"工作台巡检完成：已归位物体 {', '.join(placed) or '无'}；障碍物={'激活' if obs['obstacle']['active'] else '无'}"
    agent._log_slow("VERIFY-WS", note)
    return True, note


def save_custom_skill(agent, sk):
    cname = str(sk.args.get("name", "")).strip()
    prog = sk.args.get("skills") if isinstance(sk.args.get("skills"), list) and sk.args.get("skills") else list(agent.last_executed_program)
    if not prog:
        return False, f"尚未有可保存的动作序列，请先执行一个动作后再保存为「{cname}」"
    entry = agent.custom_skills.save(cname, prog, description=str(sk.args.get("description", "")))
    note = f"已保存自定义技能「{entry['name']}」（共 {len(prog)} 步），之后直接说出「{entry['name']}」即可复现！"
    agent._log_slow("CUSTOM-SKILL", note)
    agent.memory.record_event("custom_skill", note, agent.env.sim_time)
    return True, note
