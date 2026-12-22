# Kinesis Agent Guide (`agent.md`)

This document defines the architecture, workflows, verification standards, and engineering guardrails for AI coding agents and embodied operators working in the **Kinesis** repository.

---

## 1. Project Overview

**Kinesis** is a real-time, full-duplex world-model **Robot-Using Agent (RUA)** runtime and Sim2Real 3D workbench. It unifies:

- **4 Physical / Simulated Embodiments**
  - **Franka Emika Panda (7-DOF Arm)** — tabletop and MuJoCo physics, analytical/IK control, parallel gripper, and 3D canvas teaching.
  - **5-Finger Dexterous Hand** — Inspire RH56 / LEAP Hand / Unitree Dex3 abstraction, 19 preset gestures, 6-DOF finger targets, multi-frame sequences, and force limiting.
  - **Pollen Robotics / NVIDIA Microduck (15-DOF Desktop Biped)** — official Apache-2.0 CAD rig, 4 colorways, locomotion, gaze tracking, jaw articulation, and cross-embodiment collision tracking.
  - **Unitree Go2 / B2 (12-DOF Quadruped)** — official CAD rig, SDK2/DDS bridge, stair climbing, patrolling, and heightfield adaptation across 6 terrains.
- **5 Local On-Device Foundation Models (`rua/real_models.py`)**
  - `DINOv2-small` (visual embeddings + 16×16 saliency)
  - `Kinesis-JEPA v2` (action-conditioned world model, CEM MPC, latent surprise detection)
  - `Grounding-DINO-tiny` (open-vocabulary 2D detection)
  - `Earlybird-29M` (low-latency streaming ASR)
  - `Faster-Whisper` (multilingual ASR fallback/fusion)
- **Research & Engineering Tracks**
  - **Phases 1–28** (`rua/`, `benchmarks/`, `docs/KINESIS_PHASE*_ZH.md`): incremental physical execution, visual pick-and-place, multi-view reconstruction, contact/volume manipulation, cross-embodiment transfer, calibrated depth, passive capture review, and 6-DOF grasp servoing.
  - **JEPA v2 – v4.6** (`jepa_lab/`, `benchmarks/JEPA_V*_REPORT.md`): paired LIBERO evaluation, contact/review/physical/lifecycle/precision servoing, causal recovery, and roadmap routing.

---

## 2. Repository Map

| Path | Responsibility |
| :--- | :--- |
| `server.py` / `run.sh` | Main entrypoint launching the HTTP/WebSocket runtime and 3D Studio UI (`127.0.0.1:8790`). |
| `config.toml` | Default local runtime configuration (never store API keys here). |
| `rua/` | Core RUA runtime: dual-speed agent (`agent.py`), full-duplex voice/intent router (`omni_duplex.py`), JEPA MPC (`jepa.py`), open-motion synthesis (`motion_composer.py`), multimodal LLM bridge (`llm_bridge.py`), WebSocket/REST server (`ws_server.py`), embodiment & terrain drivers, and Phase 1–28 perception/control modules. |
| `web/` | Photoreal WebGL2 3D Studio (`index.html`, `app.js`, `renderer3d.js`, `terrains3d.js`, `benchmarks.js`), mission/replay UI (`mission.html`, `mission.js`, `inspector.js`, `review3d.js`), and static CAD/HDRI assets. |
| `jepa_lab/` | Action-conditioned JEPA training, ablations, paired LIBERO protocols, and v2–v4.6 world-model controllers. |
| `benchmarks/` | Evaluation runners, adversarial stress tests, Rapier contact bridge (`rapier26/`), archived scorecards (`results/`), and quantitative reports. |
| `tests/` | `pytest` unit and integration suites (`test_open_motion.py`, `test_phase1..28.py`, `test_v*.py`, etc.). |
| `docs/` | Architecture reviews, device specs (`MULTI_EMBODIMENT_DEVICE_SPEC.md`), Phase 1–28 Chinese reproduction guides (`KINESIS_PHASE*_ZH.md`), and GitHub Pages assets. |
| `ARCHITECTURE.md` | Full formal RUA specification and Phase 1–28 index. |
| `skill.md` | Complete catalog of all 24 registered embodied skills, schemas, composition recipes, and skill authoring guide. |

---

## 3. Dual-Speed RUA Execution Architecture

1. **Fast Loop (System 1 · 25 Hz Control + <20 ms Safety)**
   - **Perception Tracking (`rua/agent.py`)**: 3D scalar Kalman object tracker with outlier rejection, occlusion hold, and Alpha-Beta dynamic obstacle velocity extrapolation.
   - **World Model & Safety Gate (`rua/jepa.py`, `rua/agent.py`)**: Action-Conditioned JEPA CEM rollout scoring + Control Barrier Function (CBF) velocity/workspace filter + real-time Microduck collision avoidance + latent surprise self-protection.
   - **Full-Duplex Barge-In (`rua/omni_duplex.py`)**: Streaming partial-transcript pre-attention, acoustic echo suppression, instant cross-embodiment `HARD_STOP`, and non-blocking `READ_ONLY_QA`.

2. **Slow Loop (System 2 · Grounding, Planning & Verification)**
   - **Embodied Grounding (`rua/grounding.py`)**: Resolves object aliases, colors, fragility/mass attributes, spatial relations, exclusions (`除了...`), double negations, and anaphora (`它`, `手里那个`).
   - **Planning (`rua/agent.py`, `rua/motion_composer.py`, `rua/llm_bridge.py`)**: Zero-key local HTN + Open-Motion synthesis by default, hot-swappable to any OpenAI-compatible multimodal VLM (e.g., DeepSeek `deepseek-flash`) in RAM via `POST /v1/config`.
   - **Closed-Loop Verification & Memory (`rua/verification.py`, `rua/memory.py`)**: Pre-condition safe setdown before object switches, fragile speed/force priors, post-condition checks, and root-cause recovery.

---

## 4. Essential Commands

Use the repository virtual environment `.venv-bench/bin/python` when available.

### Run the 3D Studio Runtime
```bash
# Default tabletop Sim2Real studio (http://127.0.0.1:8790)
./run.sh

# Explicit launch with options
.venv-bench/bin/python server.py --host 127.0.0.1 --port 8790
.venv-bench/bin/python server.py --host 127.0.0.1 --port 8790 --physics mujoco
```

### Run Tests & Frontend Syntax Checks
```bash
# Open-ended motion synthesis & custom skill engine
.venv-bench/bin/python -m pytest -q tests/test_open_motion.py

# Phase 19-28 runtime, transfer, and 6-DOF servo suites
.venv-bench/bin/python -m pytest -q tests/test_phase19.py tests/test_phase20.py tests/test_phase21.py tests/test_phase22.py tests/test_phase23.py tests/test_phase24.py tests/test_phase25.py tests/test_phase26.py tests/test_phase27.py tests/test_phase28.py

# JEPA v4.6 suite
.venv-bench/bin/python -m pytest -q tests/test_v46.py

# Frontend JS syntax check (run whenever editing web/*.js)
node --check web/renderer3d.js web/app.js web/inspector.js web/mission.js web/review3d.js
```

### Key Benchmarks
```bash
.venv-bench/bin/python benchmarks/run_rua_agent_bench.py
.venv-bench/bin/python benchmarks/run_adversarial_stress.py
```

---

## 5. Core HTTP & WebSocket API

Base URL: `http://127.0.0.1:8790` (WebSocket: `ws://127.0.0.1:8790/ws`)

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/v1/state` | `GET` | Live 4-embodiment telemetry, JEPA metrics, active skill queue, vision/LLM status. |
| `/v1/config` | `GET`/`POST` | Inspect (masked) or hot-patch runtime config (`llm`, `omni`, `jepa`, `agent`) in memory only. |
| `/v1/command` | `POST` | Submit natural-language or voice transcript (`{"text": "...", "is_final": true, "source": "text"}`). |
| `/v1/skills` | `GET` | Return all 24 registered skill schemas (`SKILLS_SCHEMA`) and saved custom skills. |
| `/v1/skills/execute` | `POST` | Directly compile & run a structured list of skill specs (`{"label": "...", "skills": [...]}`). |
| `/v1/skills/custom` | `GET`/`POST`/`DELETE` | List, save (`from_last: true` or explicit `skills`), or delete user-taught custom skills. |
| `/v1/reset` / `/v1/disturb` | `POST` | Reset scene cleanly or inject physical disturbances (object move, obstacle, slip). |
| `/v1/hardware/*` | `GET`/`POST` | Inspect/switch drivers for Arm, DexHand, Microduck, Unitree Go2, and Exo/Wrist cameras. |
| `/v1/environment` | `GET`/`POST` | Query or switch the active 3D terrain heightfield (`optical_lab`, `outdoor_stairs_ramp`, etc.). |
| `/v1/vision/frame`, `/v1/vision/detect`, `/v1/vision/ask`, `/v1/vision/pick` | `POST` | Stream RGB frames to DINOv2/JEPA, run Grounding-DINO detection, multimodal VQA, or visual pick. |
| `/v1/mission`, `/v1/transfer/*`, `/v1/episode` | `GET`/`POST` | Phase 1–28 mission execution, sim-to-real transfer audits, and episode replay logs. |

---

## 6. Engineering & Safety Guardrails

1. **Zero Secret Persistence (Strict)**
   - Never write API keys, tokens, or credentials (`sk-...`, `hf_...`, etc.) into `config.toml`, Python/JS source files, test fixtures, markdown docs, or git commits.
   - Remote VLM credentials must be passed strictly in-memory via `POST /v1/config` or environment variables (`RUA_API_KEY`, `DEEPSEEK_API_KEY`). `RUAConfig.to_public_dict()` masks secrets on read.
   - Before every commit, scan staged/changed files for secret patterns.

2. **Physical Safety & Simulation-Only Boundaries**
   - Never bypass E-Stop (`estop`), workspace bounds (`x ∈ [-0.46, 0.46]`, `y ∈ [-0.26, 0.26]`, `z ∈ [0.06, 0.46]`), CBF velocity/clearance guards, or fragile object speed/force limits.
   - Modules marked read-only or simulation-only (`rua/passive_capture.py`, `rua/capture_review.py`, `rua/interaction.py`, `rua/neural_push.py`, `rua/grasp_servo.py`, etc.) must **never** acquire hardware actuation transport or bypass offline review gates.
   - For pure read-only queries (`READ_ONLY_QA`, `"别碰"`, `"不用动手"`), never emit actuation skills (`skills=[]`).

3. **Coordinate & Rendering Conventions**
   - Robot & physics world coordinates are **Z-up** (tabletop at `z = 0.0`).
   - `web/renderer3d.js` maps Z-up world space into Three.js Y-up space via `this.world.rotation.x = -Math.PI / 2`, so `scene(x, y, z) == world(x, -z, y)`.
   - Hide interactive UI overlays (`teachGroup`, `exoHelper`, `exoRigGroup`) during offscreen Sim2Real Exo/Wrist camera passes so DINOv2 and Grounding-DINO receive clean renders.

4. **Repository & Git Hygiene**
   - Keep commits logically batched with Conventional Commits (`feat(...)`, `fix(...)`, `test(...)`, `bench(...)`, `docs(...)`).
   - Do **not** commit promotional/social drafts (`docs/*_SOCIAL_COPY.md`), local runtime skill caches (`data/custom_skills.json`), unarchived scratch benchmark outputs, or large training shards (`jepa_lab/data/v*/`).
   - Always run targeted `pytest` tests and `node --check` (for JS edits) before pushing.
