---
name: kinesis
description: Control, choreograph, teach, and verify multi-embodiment physical actions in the Kinesis RUA runtime (Franka 7-DOF arm, 5-finger DexHand, NVIDIA Microduck 15-DOF, Unitree Go2 12-DOF, 6 terrains) via all 24 registered skills, open-ended trajectory synthesis, 3D canvas teaching, and REST/WS APIs.
---

# Kinesis Embodied Skill Reference (`skill.md`)

This manual documents every executable skill registered in `SKILLS_SCHEMA` ([rua/agent.py](rua/agent.py)), the canonical workspace entities and bounds, open-ended action synthesis patterns, 3D canvas teaching, and how to extend Kinesis with new skills.

---

## 1. Canonical Workspace Entities & Safe Bounds

### Tabletop Workspace Bounds (World Z-Up, meters)
- **X (left ↔ right)**: `[-0.46, +0.46]`
- **Y (front ↔ back)**: `[-0.26, +0.26]`
- **Z (height above table)**: `[0.06, 0.46]` (tabletop surface at `z = 0.0`)
- **Wrist tilt (`tilt`)**: `[-1.1, +1.1]` rad
- **Gripper (`gripper`)**: `0.0` (closed) to `1.0` (open)

### Canonical Entity IDs
- **Objects**:
  - `red_mug` — 红色马克杯 (`fragile=true`)
  - `blue_cube` — 蓝色方块
  - `green_bottle` — 绿色饮料瓶
  - `yellow_glass` — 黄色玻璃杯 (`fragile=true`)
  - `orange_apple` — 橙色苹果
- **Zones**:
  - `tray_a` — A区托盘 (`center=[0.33, 0.14, 0.0]`)
  - `coaster_b` — B区杯垫 (`center=[0.33, -0.11, 0.0]`)
  - `recycle_c` — C区回收盒 (`center=[-0.35, -0.14, 0.0]`)
- **Terrains (`env_id`)**:
  - `optical_lab`, `outdoor_stairs_ramp`, `rough_rocks_gravel`, `warehouse_logistics`, `home_kitchen`, `park_grass_lawn`

---

## 2. Complete Catalog of Registered Skills (24 Total)

### A. Arm Semantic Manipulation (10 Skills)

| Skill | Arguments | Control Loop | Behavior |
| :--- | :--- | :--- | :--- |
| `pick_and_place` | `obj_id`, `zone_id` | `slow+jepa+verify` | Grasp object and place onto zone with zone-eviction & post-condition verification. |
| `stack_object` | `obj_id`, `target_obj_id` | `slow+jepa+verify` | Pick `obj_id` and stack stably atop `target_obj_id` with height/alignment checks. |
| `pour_into` | `src_obj_id`, `dst_obj_id` | `slow+jepa+verify` | Pick vessel, hover above destination, tilt wrist to pour, and set back safely. |
| `pick_object` | `obj_id` | `slow+jepa+verify` | Grasp object and lift to safe carry height with tactile verification. |
| `place_held` | `zone_id` | `slow+jepa+verify` | Transport currently held object to `zone_id` and release gently. |
| `inspect_object` | `obj_id` | `fast+jepa` | Hover wrist camera over object to inspect geometry and fragility. |
| `sort_workspace` | `exclude_obj_ids?` | `slow+jepa+verify` | Sort drinkware → `coaster_b`, blocks/fruit → `tray_a`, bottle → `recycle_c` (honors exclusions). |
| `nudge_ee` | `dx`, `dy`, `dz` | `fast+safety_gate` | Immediate incremental end-effector nudge guarded by JEPA safety gate. |
| `move_home` | `{}` | `fast+jepa` | Return Franka 7-DOF arm to neutral ready posture `[0.0, -0.02, 0.30]`. |
| `release_gripper` | `{}` | `fast` | Open gripper jaws immediately. |

### B. Open-Ended Arm Motion Synthesis (7 Skills)

Use these primitives to execute **any novel or non-preset physical motion** without hardcoding rules:

| Skill | Arguments | Control Loop | Behavior |
| :--- | :--- | :--- | :--- |
| `execute_trajectory` | `label`, `waypoints=[{pos, gripper?, tilt?, hold_s?, speed?, push_contact?}]`, `relative?`, `repeat?` | `slow+jepa+cbf` | Universal 3D Cartesian keyframe executor (sanitized to workspace bounds, guarded by JEPA CEM MPC + CBF). Set `push_contact: true` for non-prehensile pushing while suppressing accidental grasps. |
| `move_to_pose` | `pos?`, `delta?`, `relative_to_obj?`, `offset?`, `tilt?`, `gripper?` | `fast+jepa+cbf` | Move to any absolute 3D pose, relative displacement, or object-relative offset. |
| `place_at_pos` | `obj_id?`, `pos:[x,y,z?]`, `label?` | `slow+jepa+verify` | Pick and place an object (or held object) at any open tabletop coordinate (not limited to preset zones). |
| `push_object` | `obj_id`, `direction?`, `target_pos?`, `zone_id?`, `distance_m?` | `slow+jepa+contact` | Non-prehensile physical pushing/sliding along a vector/cardinal direction (`left`/`right`/`forward`/`backward`) or toward a target position/zone. |
| `draw_shape` | `shape`, `center?`, `around_obj_id?`, `radius?`, `plane?('xy'\|'xz'\|'yz')`, `repeat?`, `hold_obj_id?` | `slow+jepa+cbf` | Synthesize and trace parametric 3D shapes or expressive gestures: `circle`, `square`, `triangle`, `figure8`, `heart`, `star`, `spiral`, `zigzag`, `arc`, `wave`, `nod`, `shake`, `orbit`, `tap`, `scan_table`. |
| `swap_objects` | `obj_a`, `obj_b` | `slow+jepa+verify` | Safely swap two objects using an automatic collision-free intermediate staging spot. |
| `arrange_line` | `obj_ids?`, `formation?('line'\|'column'\|'circle')`, `spacing?` | `slow+jepa+verify` | Arrange multiple objects into a clean line, column, or circular formation. |

### C. Custom User-Taught Skill Persistence (2 Skills)

| Skill | Arguments | Control Loop | Behavior |
| :--- | :--- | :--- | :--- |
| `save_custom_skill` | `name`, `description?`, `skills?` | `slow+memory` | Persist the last executed program (or explicit `skills`) under a reusable name. |
| `run_custom_skill` | `name` | `slow+jepa+dal` | Replay any saved user-taught skill by voice or API. |

### D. Multi-Embodiment Control (3 Skills)

| Skill | Arguments | Control Loop | Capabilities |
| :--- | :--- | :--- | :--- |
| `dexhand_gesture` | `gesture?`, `targets?:[6 floats]`, `sequence?:[{gesture\|targets, hold_s}]`, `force_limit?`, `mount?` | `fast+dal` | 19 presets (`open`, `power_grasp`, `pinch`, `tripod`, `point`, `ok`, `peace`, `wave`, `fist`, `thumbs_up`, `rock`, `call_six`, `count_1..count_5`, `heart_pinch`, `piano_wave`), arbitrary 6-DOF joint targets `[pinky, ring, middle, index, thumb_flex, thumb_abd]`, and timed multi-frame sequences. |
| `desktop_robot_action` | `action`, `target?`, `target_pos?`, `waypoints?`, `head?`, `beak?`, `vel?`, `emotion?`, `duration?`, `colorway?` | `fast+dal` | Microduck 15-DOF actions: `greet`, `nod`, `shake_head`, `look_at`, `walk_forward`, `walk_backward`, `turn_left`, `turn_right`, `walk_to`, `walk_to_object`, `follow_waypoints`, `circle`, `square`, `triangle`, `spin`, `dance`, `quack`, `crouch`, `curious`, `stop`, `home`. |
| `quadruped_action` | `action`, `target_pos?`, `waypoints?`, `vel?`, `radius?`, `duration?` | `fast+dal` | Unitree Go2 12-DOF actions: `stand_up`, `sit`, `stand_down`, `hello`, `stretch`, `jump`, `wiggle`, `spin`, `walk_forward`, `walk_backward`, `turn_left`, `turn_right`, `trot`, `climb_stairs`, `patrol`, `walk_to`, `follow_waypoints`, `circle`, `square`, `triangle`, `figure8`, `stop`, `home`. |

### E. Terrain & Workspace Verification (2 Skills)

| Skill | Arguments | Control Loop | Behavior |
| :--- | :--- | :--- | :--- |
| `switch_environment` | `env_id` | `slow+dal` | Synchronous barrier switching the 3D terrain heightfield `h(x, y)` before quadruped locomotion. |
| `verify_workspace` | `{}` | `slow+verify` | Active spatial audit of placed objects, zones, obstacles, and safety state. |

---

## 3. Execution & Composition Workflows

### 1. Natural Language / Voice Dispatch (`POST /v1/command`)
```bash
curl -sS -X POST http://127.0.0.1:8790/v1/command \
  -H "Content-Type: application/json" \
  -d '{"text": "在空中画一个爱心，然后让灵巧手点赞，小黄鸭走一圈", "is_final": true, "source": "text"}'
```

### 2. Direct Structured Program Execution (`POST /v1/skills/execute`)
```bash
curl -sS -X POST http://127.0.0.1:8790/v1/skills/execute \
  -H "Content-Type: application/json" \
  -d '{
    "label": "Custom Air-Write & Salute",
    "skills": [
      {
        "name": "execute_trajectory",
        "args": {
          "label": "air_arc",
          "waypoints": [
            {"pos": [-0.15, 0.02, 0.22], "gripper": 1.0, "tilt": -0.2, "speed": 0.7},
            {"pos": [0.00, 0.02, 0.34], "gripper": 1.0, "tilt": 0.0, "speed": 0.7},
            {"pos": [0.15, 0.02, 0.22], "gripper": 1.0, "tilt": 0.2, "speed": 0.7}
          ]
        }
      },
      {
        "name": "dexhand_gesture",
        "args": {
          "sequence": [
            {"gesture": "count_1", "hold_s": 0.5},
            {"gesture": "thumbs_up", "hold_s": 0.8}
          ]
        }
      }
    ]
  }'
```

### 3. Saving & Replaying Custom Skills (`/v1/skills/custom`)
```bash
# Save the last executed program as a voice-triggerable skill
curl -sS -X POST http://127.0.0.1:8790/v1/skills/custom \
  -H "Content-Type: application/json" \
  -d '{"name": "迎宾舞", "from_last": true}'

# List saved custom skills
curl -sS http://127.0.0.1:8790/v1/skills/custom

# Replay by natural language
curl -sS -X POST http://127.0.0.1:8790/v1/command \
  -H "Content-Type: application/json" \
  -d '{"text": "执行迎宾舞", "is_final": true, "source": "text"}'
```

### 4. Interactive 3D Canvas Sketching & Keyframe Teaching (Web Studio)
In `http://127.0.0.1:8790` (`#teach-toolbar`):
1. Select **`✏️ 手绘路径`** to drag directly on the `XY` horizontal or `XZ` vertical guide plane (right-click rotates camera, wheel zooms).
2. Select **`📍 关键帧`** to drop points, drag beads on the plane, **`Shift + drag`** to adjust Z elevation, or click **`📌 采当前位`** to record the live Franka EE pose.
3. Toggle per-keyframe **`夹爪:🟢开/🔴闭`** and **`推触:👉开/关`**; live waypoints sync into the right-hand **Open-Motion JSON Composer**.
4. Click **`▶ 执行(N)`** to run via JEPA+CBF MPC, or **`💾 存技能`** to persist as a named voice skill.

### 5. Hot-Enabling a Remote Multimodal VLM for Zero-Shot Creative Synthesis
Pass API keys **strictly in memory** (never write them into `config.toml` or repo files):
```bash
curl -sS -X POST http://127.0.0.1:8790/v1/config \
  -H "Content-Type: application/json" \
  -d '{
    "llm": {
      "mode": "openai_compatible",
      "base_url": "https://api.deepseek.com/v1",
      "model": "deepseek-flash",
      "api_key": "'"$DEEPSEEK_API_KEY"'",
      "timeout_sec": 25.0,
      "multimodal_vision": true
    }
  }'
```

---

## 4. Reasoning & Anti-Hallucination Rules for Agents Invoking Skills

1. **Read-Only First**: If the user asks a status/visual question, refuses motion (`"别碰"`, `"不用动手"`, `"回答我就行"`), or refers to a non-existent object, return `intent="READ_ONLY_QA"` with `skills=[]`.
2. **Negation & Safety Priority**: Treat `"别停下"` / `"don't stop"` as continuation, **not** `HARD_STOP`. Only issue `HARD_STOP` on genuine halt commands.
3. **Barrier Ordering**: Always emit `switch_environment` **before** `quadruped_action` locomotion in cross-embodiment plans.
4. **Workspace Clamping**: Keep every synthesized waypoint strictly inside `x ∈ [-0.46, 0.46]`, `y ∈ [-0.26, 0.26]`, `z ∈ [0.06, 0.46]`, and reduce speed (`≤ 0.68`) when manipulating `fragile` objects (`red_mug`, `yellow_glass`).

---

## 5. Extending Kinesis with a New Skill

When adding a new skill to the runtime:
1. **Register schema** in `SKILLS_SCHEMA` inside [rua/agent.py](rua/agent.py).
2. **Implement compiler & executor** in `_make_skill` / `_expand_skill_spec` / tick handlers in [rua/agent.py](rua/agent.py) (or trajectory generator helpers in [rua/motion_composer.py](rua/motion_composer.py)).
3. **Expose to remote VLM** by adding the concise signature to `OpenAICompatibleBridge.SYSTEM_PROMPT` in [rua/llm_bridge.py](rua/llm_bridge.py).
4. **Add regression coverage** in [tests/test_open_motion.py](tests/test_open_motion.py) and verify zero regression on `benchmarks/run_rua_agent_bench.py`.
