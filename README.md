<div align="center">

# 🦾 Kinesis

### Real-Time Full-Duplex World-Model Robot-Using Agent (RUA)

**A unified real-time full-duplex embodied agent framework for continuous physical manipulation, multi-embodiment hardware control, and Sim2Real deployment.**

🌐 **English** ([`README_EN.md`](./README_EN.md)) &nbsp;|&nbsp; [**简体中文**](./README_ZH.md)

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA_%7C_CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./rua/real_models.py)
[![MuJoCo Benchmarks](https://img.shields.io/badge/Official_MuJoCo-99%2F99_(100%25)-10B981?style=flat-square)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
[![LIBERO](https://img.shields.io/badge/LIBERO_40-40%2F40_(100%25)-059669?style=flat-square)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
[![JEPA v2](https://img.shields.io/badge/Kinesis--JEPA_v2-246_Hz_(4.06ms)-8B5CF6?style=flat-square)](./benchmarks/JEPA_ABLATION_REPORT.md)
[![Multi-Embodiment](https://img.shields.io/badge/Multi--Embodiment-Arm_%2B_DexHand_%2B_Microduck_%2B_Unitree_Go2-F59E0B?style=flat-square)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)
[![Terrains](https://img.shields.io/badge/Simulated_Terrains-6_Real--World_Environments-0EA5E9?style=flat-square)](./rua/terrains.py)

[Visual Showcase](#-visual-showcase) · [Highlights](#-core-highlights) · [Architecture](#-system-architecture) · [Benchmarks](#-quantitative-benchmarks--ablations) · [Quick Start](#-quick-start) · [Multi-Embodiment & HIL](#-multi-embodiment-hardware-bus--sim2real) · [JEPA v2 Lab](#-kinesis-jepa-v2-ablation--training) · [API](#-rest--websocket-api-reference)

</div>

---

**Kinesis** is an out-of-the-box, real-time full-duplex **Robot-Using Agent (RUA)** engineered for continuous physical space-time and real-world hardware deployment. Inside a single lightweight runtime, Kinesis unifies:

- **Omni Full-Duplex Streaming Voice Interaction** — featuring 16.8 MB 4-bit **Earlybird-29M** (80 ms predictive streaming ASR) alongside **Faster-Whisper** for mid-utterance `< 20 ms` E-Stop, barge-in replanning, and zero-interruption concurrent Q&A.
- **Trained Kinesis-JEPA v2 Visuomotor World Model** — combining **EMA Target + Full-Rank VICReg** anti-collapse, **Roll-JEPA $4\times 4$ factorized BPTT**, and **OpenSolved ZT-CTA** centered tangent alignment (`4.06 ms` / `246.3 Hz` on Apple Silicon MPS).
- **Dual-Speed Embodied Agent & 3D Spatial Memory** — `< 50 ms` System 1 motor reflexes + asynchronous System 2 hierarchical skill planner + persistent 3D object-movement ledger and temporal keyframe recall.
- **4-Channel Multi-Embodiment Hardware Bus & 6 Real-World Terrains** — simultaneous control, telemetry readback, and synchronized 4-channel hardware E-Stop across **7-DOF Robotic Arms**, **5-Finger Dexterous Hands**, **15-DOF Pollen/NVIDIA Microduck**, and **12-DOF Unitree Go2 / B2 Quadrupeds** across **6 analytically synchronized terrain arenas** (Optical Lab, Outdoor Stairs & 15° Ramp, Rough Rocks, Logistics Warehouse, Home Kitchen, Urban Grass Park).
- **Photorealistic 3D PBR Studio & Online 99-Task Official MuJoCo Verification Workbench** — live execution, 3D trajectory inspection, frame-by-frame replay, and live JEPA v2 tangent probing directly in the browser.

---

## ✨ Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/studio_overview.png" alt="Kinesis 3D PBR Studio Overview" />
      <br />
      <sub><b>HDRI PBR 3D Embodied Studio</b>: 7-DOF Franka Panda + 5-Finger Dexterous Hand + 15-DOF NVIDIA Microduck + ZED 2i dual-view optical workspace</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/assets/dexhand_microduck_closeup.png" alt="Dexterous Hand and NVIDIA Microduck Closeup" />
      <br />
      <sub><b>Zero-Clipping 5-Finger Dexterous Hand × NVIDIA Microduck</b>: 9 semantic gestures with per-finger force feedback alongside bipedal gait, gaze tracking, and expressions</sub>
    </td>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/unitree_go2_hero.png" alt="Official Unitree Go2 12-DOF CAD and Microduck" />
      <br />
      <sub><b>Official Unitree Go2 12-DOF CAD (196k tris, BSD-3-Clause) × Microduck</b>: embossed <code>Unitree / 02</code> chassis, 4D LiDAR L1 dome, analytical 3-DOF leg IK, paw-wave greeting &amp; DDS-UDP HIL bridge</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/assets/microduck_4colorways.png" alt="Official Microduck 4 Colorways CAD" />
      <br />
      <sub><b>Official Pollen / NVIDIA Microduck 15-DOF CAD (107k tris, Apache-2.0)</b>: real-time switching across all 4 official colorways — <b>Cream</b>, <b>Graphite</b>, <b>Lavender</b>, and <b>Sky</b></sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./docs/assets/terrains_6worlds.png" alt="6 Real-World Multi-Terrain Simulation Environments" width="98%" />
      <br />
      <sub><b>6 Real-World Multi-Terrain Embodied Arenas</b>: Optical Lab · Outdoor 4-Step Stairs &amp; 15° Ramp · Off-Road Rocky Gravel · Industrial Logistics Warehouse · Home Oak Kitchen · Urban Park Grass Lawn</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="./docs/assets/benchmark_workbench.png" alt="Kinesis Online Benchmark Verification Workbench" width="98%" />
  <br />
  <sub><b>Online Benchmark Verification Workbench (<code>/#benchmarks</code>)</b>: live execution, interactive 3D trajectory inspection, and replay across all 99 official MuJoCo tasks plus the 4-model JEPA v2 ablation dashboard</sub>
</p>

<p align="center">
  <img src="./docs/assets/mujoco_dualview_collage.png" alt="MuJoCo Dual-View Sim2Real Collage" width="98%" />
  <br />
  <sub><b>Official MuJoCo Dual-View (Exo + Wrist) Closed-Loop Captures</b>: robosuite Franka Panda &amp; all 4 Official LIBERO suites</sub>
</p>

---

## 🌟 Core Highlights

| Pillar | Capabilities & Measured Metrics | Key Modules |
| :--- | :--- | :--- |
| **🎙️ Omni Full-Duplex & Predictive ASR** | Integrates **`sahilmahendrakar/Earlybird-29M`** (16.8 MB 4-bit, 80 ms step, mid-utterance `HARD_STOP` at `0.40 s`) and **`Systran/faster-whisper-tiny`**; `< 20 ms` partial E-Stop (P50 `0.024 ms`), `0.0%` fragile drop rate, concurrent non-blocking Q&A, and live barge-in redirection | [`rua/omni_duplex.py`](./rua/omni_duplex.py)<br/>[`rua/earlybird_asr.py`](./rua/earlybird_asr.py) |
| **🧠 Kinesis-JEPA v2 World Model** | Unifies **EMA Target + Full-Rank VICReg**, **Roll-JEPA $4\times 4$ BPTT**, **ZT-CTA Centered Tangent Alignment**, and a causal-confusion-free chunk actor (`5.93M` params, **`4.06 ms` / `246.3 Hz`** on MPS): `cos(t+16) = 0.9751`, `Effective Rank = 19.87` (**4.44×** no-EMA Roll-JEPA), unseen opposite-verb accuracy **`50.0%`**, and **2×** Roll-JEPA pure-visual closed-loop LIBERO SR | [`jepa_lab/models.py`](./jepa_lab/models.py)<br/>[`rua/jepa.py`](./rua/jepa.py)<br/>[`rua/real_models.py`](./rua/real_models.py) |
| **⚡ 5/5 On-Device Foundation Model Hub** | Runs 100% locally with zero cloud API keys: `facebook/dinov2-small` (MPS `43.5 FPS`), `Kinesis-JEPA v2` (MPS `246 Hz`), `IDEA-Research/grounding-dino-tiny` (172M open-vocab detector), `Earlybird-29M` (29M 4-bit), and `Faster-Whisper-tiny` (39M int8) — plus `/v1/config` hot-swap to any OpenAI-compatible VLM/LLM | [`rua/real_models.py`](./rua/real_models.py)<br/>[`rua/llm_bridge.py`](./rua/llm_bridge.py) |
| **🤖 3-Channel Multi-Embodiment Bus** | Zero-breaking additive DAL supporting concurrent multi-device control and synchronized 3-channel hardware E-Stop:<br/>• **Ch-1 Robotic Arms**: Franka Panda/FR3 UDP (`:9100`) · LeRobot SO-100 Serial · UR3e/5e TCP<br/>• **Ch-2 Dexterous Hands**: Inspire RH56 Modbus-RTU · LEAP 16-DOF Dynamixel 2.0 · Unitree Dex3 (`:9205`)<br/>• **Ch-3 Desktop Robots**: **NVIDIA Microduck / Open Duck Mini (15-DOF)** UDP & Feetech STS3215 (`:9200`) · Reachy Mini | [`rua/real_robots.py`](./rua/real_robots.py)<br/>[`rua/dexterous_hand.py`](./rua/dexterous_hand.py)<br/>[`rua/desktop_robots.py`](./rua/desktop_robots.py) |
| **📷 Sim2Real Dual-View & 3D PBR** | WebGL2 real HDRI studio maps (`lab_studio.hdr` / `warm_room.hdr`) + 134,888-triangle Franka Panda CAD mesh + synchronized `Exo ZED 2i` & `Wrist RealSense D435i` feeds, with one-click switching to live WebRTC, OpenCV USB/RTSP, or Intel RealSense D435i cameras | [`web/renderer3d.js`](./web/renderer3d.js)<br/>[`rua/real_cameras.py`](./rua/real_cameras.py) |
| **📊 99-Task Official MuJoCo Benchmarks** | Full zero-shot coverage across **Gymnasium-Robotics** (Fetch + FrankaKitchen), **Meta-World MT50**, **robosuite v1.4.1**, and **Official LIBERO 40**, achieving **99/99 tasks solved (`239/247 = 96.8%` episodes)** with live browser replay & 3D diagnostics at `/#benchmarks` | [`benchmarks/official/`](./benchmarks/official/)<br/>[`web/benchmark_lab.js`](./web/benchmark_lab.js) |

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph L1["Layer 1 · Omni Full-Duplex Interaction Layer"]
        ASR["Earlybird-29M (80ms Streaming EN) · Faster-Whisper (ZH/EN) · Text"]
        Arb["Full-Duplex Arbiter: HARD_STOP (<20ms) | BARGE_IN | READ_ONLY_QA | MULTI-EMBODIMENT"]
        ASR --> Arb
    end

    subgraph L2["Layer 2 · Dual-Speed Embodied Agent & 3D Spatial Memory"]
        S1["System 1 Fast Loop (<50ms)<br/>E-Stop · Slip Hold · Nudge · Concurrent Q&A"]
        S2["System 2 Slow Loop (Async)<br/>HTN/VLM Skill Planner · Grounding-DINO · Surprise Reflection"]
        Mem["Embodied Spatial Memory<br/>3D Object Ledger · Temporal Keyframes · Event Recall"]
        S1 <--> Mem
        S2 <--> Mem
    end

    subgraph L3["Layer 3 · World Model & 5/5 Local Model Hub"]
        Hub["On-Device Model Hub (Apple MPS / CUDA / CPU)<br/>DINOv2-small · Kinesis-JEPA v2 (4.06ms) · Grounding-DINO · Earlybird-29M · Faster-Whisper"]
        MPC["SE(3) CEM MPC (K=64, H=8) + ZT-CTA Goal Synthesis z_goal = z_t + m_hat<br/>Real-Time Visual Surprise ℰ_t + Dynamic Obstacle Avoidance"]
        Hub --> MPC
    end

    subgraph L4["Layer 4 · 3-Channel Multi-Embodiment DAL & Sim2Real Hardware"]
        Ch1["Ch-1 Robotic Arms<br/>Franka 7-DOF · SO-100 · UR5e"]
        Ch2["Ch-2 Dexterous Hands<br/>Inspire RH56 · LEAP 16-DOF · Dex3"]
        Ch3["Ch-3 Desktop Robots<br/>NVIDIA Microduck 15-DOF · Reachy Mini"]
        Cam["Dual-View Vision<br/>HDRI WebGL2 · WebRTC · OpenCV · RealSense D435i"]
    end

    L1 --> L2 --> L3 --> L4
```

See [`ARCHITECTURE.md`](./ARCHITECTURE.md) for the formal RUA specification and Sim2Real progression path.

---

## 📊 Quantitative Benchmarks & Ablations

### 1. Official 99-Task MuJoCo Embodied Benchmarks (Zero-Shot · v4)

Evaluated strictly with each suite's native `check_success()` / `info["success"]` (full details in [`benchmarks/OFFICIAL_BENCHMARK_REPORT.md`](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)):

| Official Benchmark Suite | Scale | v1 Baseline | v4 Final | Gain vs v1 | Key Highlights |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Gymnasium-Robotics · Fetch** | 4 tasks × 10 = 40 eps | 87.5% | **92.5%** (`37/40`) | +5.0% | `FetchSlide-v4` error reduced **3.9×** |
| **Gymnasium-Robotics · `FrankaKitchen-v1`** | 4 subtasks × 5 = 5 eps | `1.0 / 4` | **`4.0 / 4.0` (100%)** | +3.0 subtasks | 7-DOF `mj_jacSite` DLS IK |
| **Meta-World · MT50** (incl. MT10) | 50 tasks × 3 = 150 eps | 57.3% | **97.3%** (`50/50` solved) | +40.0% | **MT10 `100.0%` (`30/30`)** · `9.3 s` full suite |
| **robosuite v1.4.1 (Franka Panda)** | 4 tasks × 3 = 12 eps | 41.7% | **91.7%** (`4/4` solved) | +50.0% | `Lift/Stack/Door` 100% · MPS DINOv2 `19–23 ms` |
| **Official LIBERO (All 4 Suites)** | 40 BDDL tasks | 27.5% | **100.0%** (`40/40`) | +72.5% | `Spatial / Object / Goal / 10` all 10/10 |
| **Overall Total** | **99 tasks · 247 eps** | `55 / 99` | **`99 / 99` (100% coverage)** | **+44 tasks** | **`239 / 247` eps (`96.8%`) · 93 perfect scores** |

### 2. Kinesis-JEPA v2 Controlled 4-Model Ablation (Apple M3 Max MPS & Pure-Visual Closed-Loop LIBERO)

Trained and evaluated under identical protocols on **4,706 real dual-view MuJoCo LIBERO frames + bidirectional verb clips**, with **zero privileged 3D object coordinates** (full report: [`benchmarks/JEPA_ABLATION_REPORT.md`](./benchmarks/JEPA_ABLATION_REPORT.md)):

| Model | Params | `cos(t+16)` ↑ | `rel_L2(t+16)` ↓ | `EffRank` ↑ | Surprise ROC-AUC ↑ | Zero-Shot Verb Reversal ↑ | Pure-Visual LIBERO SR ↑ | MPS Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0 · Kinesis Online Linear (Prev Baseline)** | `0.36M` | `0.5625` | `1.5841` | `24.60` *(fixed QR)* | `0.7517` *(slip 0.51)* | `0.0%` | `0/8 (0.0%)` | `1.29 ms` |
| **M1 · Roll-JEPA** (`h=4×4` BPTT · no EMA) | `2.84M` | `0.9561` | `0.2698` | `4.48` ⚠️*(rank shrink)* | **`0.9756`** | `0.0%` | `1/8 (12.5%)` | `3.00 ms` |
| **M2 · OpenSolved-JEPA** (ZT-CTA Tangent) | `4.53M` | `0.8837` | `0.4561` | `7.01` | `0.9601` | `16.7%` | `0/8 (0.0%)` | `7.61 ms` |
| **M3 · Kinesis-JEPA v2 (Production)** | **`5.93M`** | **`0.9751` ★** | **`0.1692` ★** | **`19.87` ★ (4.4× M1)** | `0.9224` *(tp 1.00)* | **`50.0%` ★** | **`2/8 (25.0%)` ★ (2× M1)** | **`4.06 ms` (`246 Hz`)** |

### 3. Built-in 5-Suite End-to-End System Benchmarks

Full metrics in [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md):
- **LIBERO-Style Manipulation**: `10/10 (100%)`, mean placement error `11.0 mm`, `6.9×` real-time factor
- **JEPA Dynamic Obstacle Avoidance Ablation**: Full MPC `100%` (min clearance `+36.1 mm`) vs. no-obstacle ablation `80%` (`-11.7 mm` intrusion, `2.8×` more alerts)
- **JEPA Surprise Detection & Recovery**: `TPR 100% / FPR 0%`, `11.24×` SNR separation, `4/4 (100%)` disturbance recovery
- **Omni Full-Duplex & Spatial Memory**: Partial E-Stop P50 `0.024 ms`, `0.0%` fragile drops, `100%` non-blocking concurrent Q&A, `100%` memory recall
- **7-DOF Franka IK & UDP HIL**: 50-point IK P95 error `1.52 mm` (`2.46 ms`); 200-packet UDP HIL `0%` loss, P50 RTT `0.097 ms`

---

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/isLinXu/Kinesis.git
cd Kinesis

# Recommended: Python 3.10–3.12 virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch Kinesis Studio

```bash
./run.sh
# Or specify a custom Python binary and host/port
KINESIS_PYTHON=python3 ./run.sh --host 127.0.0.1 --port 8790
```

Your browser opens automatically to:
- **🦾 3D Embodied Studio**: `http://127.0.0.1:8790` — Dual-View PBR workspace, full-duplex voice barge-in, 5-finger Dexterous Hand, NVIDIA Microduck, and live hardware connections
- **📊 Online Benchmark Workbench**: `http://127.0.0.1:8790/#benchmarks` — Live execution & 3D trajectory replay for all 99 official MuJoCo tasks plus the **4-Model JEPA v2 Ablation Dashboard & Interactive ZT-CTA Probe**

> **Note**: On first run, open-source Hugging Face models (`facebook/dinov2-small`, `IDEA-Research/grounding-dino-tiny`, `sahilmahendrakar/Earlybird-29M`, `Systran/faster-whisper-tiny`) cache locally automatically. The trained production checkpoint `jepa_lab/checkpoints/kinesis_jepa_v2.pt` is bundled directly in the repository and hot-loads automatically on startup.

### 3. Run Verification & Benchmarks

```bash
# Full end-to-end regression suite (JEPA MPC, Omni Full-Duplex, HTTP/WS, HIL, 5 models, multi-embodiment)
python3 tests/verify_rua.py

# Built-in 5-suite system & ablation benchmarks
python3 benchmarks/run_benchmarks.py

# (Optional) Full 99-task official MuJoCo suite (requires mujoco, gymnasium-robotics, metaworld, robosuite, LIBERO)
python3 benchmarks/official/run_full_official_benchmarks.py --suites all
```

---

## 🦾 Multi-Embodiment Hardware Bus & Sim2Real

Kinesis ships with **3 standalone Hardware-in-the-Loop (HIL) UDP protocol bridges** for local verification alongside physical Serial/RS485/TCP drivers, all sharing velocity/force guardrails and synchronized 3-channel hardware E-Stop (see [`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)):

```bash
# Terminal 1: Franka Emika Panda / FR3 7-DOF Arm HIL Bridge (udp://127.0.0.1:9100)
python3 tools/hil_robot_bridge.py --host 127.0.0.1 --port 9100

# Terminal 2: NVIDIA Microduck / Open Duck Mini 15-DOF HIL Bridge (udp://127.0.0.1:9200)
python3 tools/hil_microduck_bridge.py --host 127.0.0.1 --port 9200

# Terminal 3: 5-Finger Dexterous Hand (Inspire RH56 / LEAP / Dex3) HIL Bridge (udp://127.0.0.1:9205)
python3 tools/hil_dexhand_bridge.py --host 127.0.0.1 --port 9205

# Terminal 4: Unitree Go2 / B2 12-DOF Quadruped SDK2/DDS HIL Bridge (udp://127.0.0.1:9215)
python3 tools/hil_unitree_bridge.py --host 127.0.0.1 --port 9215
```

From the Studio's **Real Models & Hardware** panel, connect to any HIL bridge or switch to real hardware drivers (LeRobot SO-100, UR5e TCP, Inspire RH56 RS485 Modbus-RTU, LEAP Hand Dynamixel 2.0, Open Duck Mini Feetech STS3215) as well as live browser WebRTC, OpenCV USB/RTSP, or Intel RealSense D435i cameras.

---

## 🧪 Kinesis-JEPA v2 Ablation & Training

Reproduce the full 4-model controlled ablation (`M0 Linear` / `M1 Roll-JEPA` / `M2 OpenSolved ZT-CTA` / `M3 Kinesis-JEPA v2`) and pure-visual closed-loop MuJoCo LIBERO evaluation:

```bash
# 1. Collect dual-view MuJoCo LIBERO + bidirectional verb-displacement dataset
python3 jepa_lab/dataset.py

# 2. Train & evaluate all 4 models on MPS/CUDA
python3 jepa_lab/train_and_eval.py

# Or retrain only the production Kinesis-JEPA v2 checkpoint
python3 jepa_lab/train_and_eval.py --only-m3
```

---

## 📡 REST & WebSocket API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/ws` | `WS` | 25 Hz live state telemetry, streaming `Earlybird-29M` PCM audio chunks, barge-in voice control, and 3-channel hardware commands |
| `/v1/state` · `/v1/skills` | `GET` | Full multi-embodiment / JEPA / spatial-memory snapshot and 12 registered embodied skills |
| `/v1/config` | `GET/POST` | Hot-swap between local zero-key planner and external OpenAI-compatible VLM/LLM; tune JEPA MPC params live |
| `/v1/models` · `/v1/models/load` | `GET/POST` | Inspect status and on-demand load all 5/5 local foundation models |
| `/v1/vision/frame` · `/v1/vision/detect` | `POST` | Live DINOv2 + Kinesis-JEPA v2 dual-view surprise inference & Grounding-DINO open-vocab detection |
| `/v1/jepa/benchmark` · `/v1/jepa/predict` | `GET/POST` | Retrieve 4-model ablation metrics & run live ZT-CTA verb-tangent probe + 16-step rollout |
| `/v1/asr` | `POST` | Unified local ASR router (`Earlybird-29M` predictive EN / `Faster-Whisper` multilingual) |
| `/v1/hardware` · `/v1/hardware/{robot,dexhand,desktop_robot,camera}` | `GET/POST` | Scan and hot-connect 3-channel hardware drivers and physical cameras |
| `/v1/dexhand/{state,command}` · `/v1/desktop_robot/{state,command}` | `GET/POST` | Concurrent telemetry readback and control for Dexterous Hands & NVIDIA Microduck |
| `/v1/benchmarks/{catalog,run,run_batch,stop,trajectory}` | `GET/POST` | Drive live visual MuJoCo benchmark runs and interactive 3D trajectory replay |

---

## 📁 Project Structure

```text
Kinesis/
├── server.py                       # Async HTTP + RFC 6455 WebSocket entrypoint
├── run.sh                          # Portable one-click launcher
├── config.toml                     # Runtime, JEPA MPC, and model-bridge config
├── requirements.txt                # Core & on-device model dependencies
├── rua/                            # 4-layer RUA core runtime
│   ├── omni_duplex.py              # Layer 1 · Full-duplex arbiter, <20ms E-Stop & concurrent Q&A
│   ├── earlybird_asr.py            # Layer 1 · Earlybird-29M 4-bit 80ms predictive streaming ASR
│   ├── agent.py & memory.py        # Layer 2 · Dual-speed planner & 3D spatial memory ledger
│   ├── llm_bridge.py               # Layer 2 · Zero-dependency OpenAI-compatible hot-swap client
│   ├── jepa.py & real_models.py    # Layer 3 · JEPA CEM MPC & 5/5 local foundation model hub
│   ├── embodiment.py & franka_kinematics.py  # Layer 4 · 7-DOF Franka analytic IK & physics
│   ├── real_robots.py & real_cameras.py      # Layer 4 · Arm & dual-view real camera drivers
│   ├── dexterous_hand.py           # Layer 4 · Inspire RH56 / LEAP / Dex3 dexterous hand drivers
│   ├── desktop_robots.py           # Layer 4 · NVIDIA Microduck / Reachy Mini desktop robot drivers
│   └── runtime.py & ws_server.py & benchmark_manager.py
├── jepa_lab/                       # Kinesis-JEPA v2 comparative ablation & training suite
│   ├── dataset.py                  # Dual-view MuJoCo LIBERO + bidirectional verb dataset builder
│   ├── models.py                   # M0 Linear / M1 Roll-JEPA / M2 ZT-CTA / M3 Kinesis-JEPA v2
│   ├── train_and_eval.py           # 4-model MPS training + pure-visual closed-loop LIBERO eval
│   └── checkpoints/kinesis_jepa_v2.pt  # Trained production checkpoint (5.93M, MPS 4.06ms)
├── web/                            # HDRI PBR 3D Sim2Real Studio & Online Benchmark Lab UI
│   ├── index.html & style.css & app.js
│   ├── renderer3d.js               # Three.js WebGL2 PBR (Franka + DexHand + Microduck)
│   ├── benchmark_lab.js            # 99-task replay inspector & JEPA v2 ablation probe UI
│   ├── assets/                     # Franka 3D CAD meshes & real studio HDRI maps
│   └── vendor/                     # Bundled offline Three.js modules
├── tools/                          # Standalone 3-channel HIL UDP protocol bridges
├── benchmarks/                     # Built-in 5-suite & 99-task official MuJoCo benchmark harnesses
├── tests/verify_rua.py             # End-to-end automated verification suite
└── docs/                           # Multi-embodiment specs & visual showcase assets
```

---

## 📚 Documentation

- [System Architecture (`ARCHITECTURE.md`)](./ARCHITECTURE.md)
- [Multi-Embodiment Integration Spec: Dexterous Hands × NVIDIA Microduck (`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)
- [Official 99-Task MuJoCo Benchmark Report (`benchmarks/OFFICIAL_BENCHMARK_REPORT.md`)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
- [Kinesis-JEPA v2 Controlled Ablation & Training Report (`benchmarks/JEPA_ABLATION_REPORT.md`)](./benchmarks/JEPA_ABLATION_REPORT.md)
- [Built-in 5-Suite Quantitative Benchmark Report (`benchmarks/BENCHMARK_REPORT.md`)](./benchmarks/BENCHMARK_REPORT.md)

---

## 📄 License

Released under the [Apache License 2.0](./LICENSE).
