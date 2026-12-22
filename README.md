<div align="center">

# 🦾 Kinesis

### Voice control, robot simulation and benchmark replay

Ask the arm to pick up the red mug, then interrupt it and ask for the green bottle. Watch the gripper, wrist camera and task log respond in the same browser window.

🌐 **English** ([`README_EN.md`](./README_EN.md)) &nbsp;|&nbsp; [**简体中文**](./README_ZH.md) &nbsp;|&nbsp; 🌍 [**Project Page**](https://islinxu.github.io/Kinesis/) &nbsp;|&nbsp; 🤗 [**Hugging Face (8 JEPA Models)**](https://huggingface.co/gatilin) &nbsp;|&nbsp; 🎬 [**HD Demo Video**](./docs/assets/kinesis_demo.mp4)

[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-0EA5E9?style=flat-square&logo=githubpages&logoColor=white)](https://islinxu.github.io/Kinesis/)
[![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-8_JEPA_Models-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/gatilin)
[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA_%7C_CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./rua/real_models.py)
[![MuJoCo Benchmarks](https://img.shields.io/badge/MuJoCo-99_tasks-10B981?style=flat-square)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
[![JEPA v2](https://img.shields.io/badge/Kinesis--JEPA_v2-246_Hz_%C2%B7_0.9976_AUC-8B5CF6?style=flat-square)](https://huggingface.co/gatilin/Kinesis-JEPA-v2)
[![Stress Safety](https://img.shields.io/badge/Chaos_Safety_Violations-0.0%25_(0%2F100)-059669?style=flat-square)](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)
[![Voice Duplex](https://img.shields.io/badge/Voice_Duplex_I%2FO-25%2F26_(96.2%25)-14B8A6?style=flat-square)](./benchmarks/VOICE_DUPLEX_REPORT.md)
[![Multi-Embodiment](https://img.shields.io/badge/4_Channels-Arm_%2B_DexHand_%2B_Microduck_%2B_Unitree_Go2-F59E0B?style=flat-square)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)

[Demo Video](#demo) · [Visual Showcase](#-visual-showcase) · [Highlights](#-core-highlights) · [Architecture](#-system-architecture) · [Benchmarks](#-quantitative-benchmarks--ablations) · [HF Model Zoo](#-hugging-face-jepa-model-zoo) · [Quick Start](#-quick-start) · [Hardware Bus](#-multi-embodiment-hardware-bus--sim2real) · [JEPA v2 Lab](#-kinesis-jepa-v2-ablation--robust-training) · [API](#-rest--websocket-api-reference) · [Citation](#-citation)

</div>

---

Kinesis runs locally. Try the simulator without robot hardware or a cloud API key. The first launch downloads model weights. After installation, run `./run.sh` and choose **②** for voice interruption or **④** for obstacle replanning in [Studio](http://127.0.0.1:8790/).

<a id="demo"></a>

## 🎬 Workbench demos

<p align="center">
  <a href="https://islinxu.github.io/Kinesis/#demo">
    <img src="./docs/assets/kinesis_demo_preview.gif" alt="Kinesis 1080p Code2Video v3 & Live 3D Workbench Demo Preview" width="92%" />
  </a>
  <br />
  <sub>
    <b>Watch on the <a href="https://islinxu.github.io/Kinesis/#demo">Interactive Project Page</a></b> ·
    🎬 <a href="./docs/assets/kinesis_demo.mp4"><b>Full Code2Video v3 Showcase (56s · 1080p · Voiceover)</b></a> &nbsp;|&nbsp;
    🖥️ <a href="./docs/assets/kinesis_workbench_demo.mp4"><b>3D Workbench Demo Reel (49s · 1080p)</b></a>
    <br />
    <i>Frame-stepped simulator recordings show target changes, moving obstacles and robot controls, followed by cached benchmark playback.</i>
  </sub>
</p>

| Showcase time | What to watch |
| --- | --- |
| 00:04 | Simulated voice interruption, a new target and a wrist-camera replay |
| 00:15.5 | The mug shifts and a moving obstacle enters the arm’s path |
| 00:27 | DexHand gestures, Microduck and Go2 on different terrain |
| 00:42 | A saved benchmark run with two camera views and a 3D trajectory |

[Chinese subtitles](./docs/assets/kinesis_demo.zh.srt) · [Recorder](./tools/code2video/record_workbench.py) · [Motion check](./tools/code2video/check_motion.py)

### JEPA v4.5 · Precision placement on 40 LIBERO tasks

The three policies shared eight new layouts per task (streams 510–517). First success was the primary outcome. Sustained success required five successful steps with the gripper open and five more during retreat. The report includes three additional controls and stress tests.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v4.1 ReviewServo | 214/320 | 175/320 | 34/80 | 36/64 |
| v4.4 Lifecycle | 204/320 | 188/320 | 41/80 | 45/64 |
| v4.5 Precision | 202/320 | 190/320 | 40/80 | 46/64 |

Precision gained 12 sustained successes and lost 10 against Lifecycle. Neither improvement in sustained success over the two baselines was statistically significant in task-level tests. Under forced opening during transport, Precision sustained success on 10/80 starts, compared with 29/80 for Lifecycle and 28/80 for ReviewServo.

[Explore 4,320 episodes](https://islinxu.github.io/Kinesis/jepa-v45/index.html) · [Diagnostics](./benchmarks/JEPA_V45_PAIRED.md) · [Paired CSV](./benchmarks/results/v45/paired_diagnostics.csv)

### JEPA v4.4 · Grasp lifecycle on 40 LIBERO tasks

Each policy ran on the same eight new layouts per task (streams 490–497). First success was the primary outcome. Sustained success required five successful steps with the gripper open and five more during retreat. The full report also covers v4.2 and ablations.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v4.1 ReviewServo | 224/320 | 170/320 | 35/80 | 29/64 |
| v4.3 Causal | 195/320 | 181/320 | 36/80 | 42/64 |
| v4.4 Lifecycle | 217/320 | 196/320 | 41/80 | 44/64 |

ReviewServo reached the goal most often. Lifecycle sustained success most often, gaining 26 episodes over ReviewServo and 15 over Causal. Only the sustained gain over ReviewServo was statistically significant in unadjusted task-level tests. Retrying an empty grasp restored all eight cream cheese basket placements lost by Causal.

[Explore 3,200 episodes](https://islinxu.github.io/Kinesis/jepa-v44/index.html) · [Diagnostics](./benchmarks/JEPA_V44_REPORT.md) · [Paired CSV](./benchmarks/results/v44/paired_diagnostics.csv)

### JEPA v4.3 · Recovery timing on 40 LIBERO tasks

The three policies ran on the same eight new layouts per task (streams 470–477). First success was the primary outcome. Sustained success required five successful steps with the gripper open and five more during retreat.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v4.1 ReviewServo | 217/320 | 178/320 | 36/80 | 33/64 |
| v4.2 PhysicalServo | 206/320 | 165/320 | 30/80 | 34/64 |
| v4.3 Causal | 195/320 | 182/320 | 42/80 | 40/64 |

Compared with ReviewServo, v4.3 reached the goal 22 fewer times but sustained success four more times. The drop in first success was statistically significant in a task-level permutation test. Neither gain in sustained success was significant. On the stove task with one moka pot, sustained success rose from 0/8 to 8/8. For cream cheese in the basket it fell from 8/8 to 0/8.

[Explore 2,480 episodes](https://islinxu.github.io/Kinesis/jepa-v43/index.html) · [Diagnostics](./benchmarks/JEPA_V43_REPORT.md) · [Paired CSV](./benchmarks/results/v43/paired_diagnostics.csv)

### JEPA v4.2 · PhysicalServo on 40 LIBERO tasks

Each policy ran on the same eight new layouts per task (streams 450–457). Sustained success requires ten successful checks after opening the gripper, five while stationary and five during retreat. The full report also includes v4.0 and ablations.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.9 Adaptive | 221/320 | 182/320 | 34/80 | 36/64 |
| v4.1 ReviewServo | 228/320 | 183/320 | 35/80 | 36/64 |
| v4.2 PhysicalServo | 212/320 | 169/320 | 34/80 | 33/64 |

PhysicalServo recorded 14 fewer sustained successes than ReviewServo and 13 fewer than Adaptive. Two tasks accounted for 11 of those losses against each baseline, moving a bowl from the stove to a plate and placing cream cheese in a bowl. Neither overall difference was statistically significant in the task-level permutation test.

[Explore 2,560 episodes](https://islinxu.github.io/Kinesis/jepa-v42/index.html) · [Diagnostics](./benchmarks/JEPA_V42_REPORT.md) · [Paired CSV](./benchmarks/results/v42/paired_diagnostics.csv)

### JEPA v4.1 · ReviewServo on 40 LIBERO tasks

All three policies ran on the same six new layouts per task (streams 430–435). Sustained success requires the task to remain solved through five steps holding the gripper open and five steps retreating.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.9 Adaptive | 163/240 | 136/240 | 28/60 | 27/48 |
| v4.0 ContactServo | 155/240 | 133/240 | 25/60 | 29/48 |
| v4.1 ReviewServo | 165/240 | 138/240 | 28/60 | 28/48 |

ReviewServo gained 13 sustained successes and lost eight against ContactServo. Against Adaptive it gained six and lost four. Neither overall difference in sustained success was statistically significant. On the lower-drawer task, ReviewServo matched Adaptive at 4/6, up from 0/6 for ContactServo.

[Explore 1,240 episodes](https://islinxu.github.io/Kinesis/jepa-v41/index.html) · [Diagnostics](./benchmarks/JEPA_V41_REPORT.md) · [Paired CSV](./benchmarks/results/v41/paired_diagnostics.csv)

### JEPA v4.0 · ContactServo on 40 LIBERO tasks

Both policies ran on six new layouts per task (streams 410–415). Sustained success requires the task to remain solved through five steps holding the gripper open and five steps retreating.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.9 Adaptive | 164/240 | 133/240 | 24/60 | 27/48 |
| v4.0 ContactServo | 158/240 | 132/240 | 21/60 | 29/48 |

ContactServo gained six sustained successes and lost seven against Adaptive. It finished three fewer long-horizon episodes and two more held-out episodes with sustained success. The FusionServo comparison is pending.

[Explore 960 episodes](https://islinxu.github.io/Kinesis/jepa-v40/ablation.html) · [Diagnostics](./benchmarks/JEPA_V40_DIAGNOSTICS.md) · [Paired CSV](./benchmarks/results/v40/paired_diagnostics.csv)

### JEPA v3.9 · Three policies on 40 LIBERO tasks

Each policy ran from the same four new layouts per task (streams 396–399). Sustained success requires the task to remain solved for all ten steps after opening the gripper. These layouts differ from the v3.8 study.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.6 FusionServo | 104/160 | 97/160 | 14/40 | 22/32 |
| v3.8 Hierarchy | 106/160 | 89/160 | 15/40 | 19/32 |
| v3.9 Adaptive | 110/160 | 90/160 | 17/40 | 19/32 |

Adaptive gained 8 sustained successes and lost 15 against FusionServo. Against Hierarchy it gained 13 and lost 12. Adaptive led on LIBERO-10 (17/40), while FusionServo retained the most successes overall (97/160). Neither overall difference in sustained success was statistically significant.

[Explore 160 matched starts](https://islinxu.github.io/Kinesis/jepa-v39/index.html) · [Ablations and disturbances](https://islinxu.github.io/Kinesis/jepa-v39/ablation.html) · [Analysis](./benchmarks/JEPA_V39_PAIRED.md) · [Paired CSV](./benchmarks/results/v39_paired/paired.csv)

### JEPA v3.8 · Three policies on 40 LIBERO tasks

Each policy ran from the same two new layouts per task (streams 388 and 389). Sustained success requires the task to remain solved for all ten steps after opening the gripper. These layouts differ from the v3.7 study.

| Policy | First success | Sustained | LIBERO-10 sustained | Held-out instructions sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.6 FusionServo | 50/80 | 44/80 | 5/20 | 10/16 |
| v3.7 SearchServo | 44/80 | 39/80 | 3/20 | 7/16 |
| v3.8 Hierarchy | 53/80 | 46/80 | 8/20 | 10/16 |

Hierarchy gained eight sustained successes and lost six against FusionServo. All three net gains on LIBERO-10 came from placing two mugs or loading a basket. Goal lost one overall. With only two layouts per task, neither overall advantage was statistically significant.

[Explore 80 matched starts](https://islinxu.github.io/Kinesis/jepa-v38/index.html) · [Ablations and disturbances](https://islinxu.github.io/Kinesis/jepa-v38/ablation.html) · [Analysis](./benchmarks/JEPA_V38_PAIRED.md) · [Paired CSV](./benchmarks/results/v38_paired/paired.csv)

### JEPA v3.7 · Three controllers on 40 LIBERO tasks

FusionServo sustained the goal most often (50/80). SearchServo sustained it in 38/80 trials, with half of the 12-trial gap coming from long-horizon tasks. All three used starts 40 and 45. Sustained success requires ten consecutive successful steps with the gripper open.

| Controller | First success | Sustained | Long-horizon sustained | Held-out sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.6 LearnedServo | 51/80 | 43/80 | 6/20 | 11/16 |
| v3.6 FusionServo | 56/80 | 50/80 | 9/20 | 11/16 |
| v3.7 SearchServo | 44/80 | 38/80 | 3/20 | 8/16 |

The original study ran 400 episodes. We added 120 baseline runs to complete the comparison. In a separate forced-opening test within v3.7, correction enabled six more sustained successes than disabling it. All six were short tasks.

[Interactive results (中文)](https://islinxu.github.io/Kinesis/jepa-v37/index.html) · [Ablations (中文)](https://islinxu.github.io/Kinesis/jepa-v37/ablation.html) · [Study and analysis](./benchmarks/JEPA_V37_REPORT.md) · [Paired CSV](./benchmarks/results/v37_paired/paired.csv)

### JEPA v3.6 · Four controllers on 40 LIBERO tasks

FusionServo reached the goal in 50/80 trials (62.5%) and sustained it for ten open-gripper steps in 42/80 (52.5%). All four controllers used the same two starts (35 and 36) on each task, for 320 simulated trials.

| Controller | First success | Sustained | Long-horizon sustained | Held-out sustained |
| --- | ---: | ---: | ---: | ---: |
| v3.5 PlacementServo | 37/80 | 37/80 | 3/20 | 0/16 |
| v3.5 OpenServo | 36/80 | 31/80 | 3/20 | 0/16 |
| v3.6 LearnedServo | 47/80 | 40/80 | 4/20 | 9/16 |
| v3.6 FusionServo | 50/80 | 42/80 | 4/20 | 8/16 |

Compared with LearnedServo, FusionServo raised long-horizon first successes from 4 to 7, but both sustained 4/20. Sustained successes on instructions held out from template fitting fell from 9 to 8. In 18 separate forced missed-grasp trials, FusionServo recovered and sustained success in 3/6 cases and LearnedServo in 1/6.

[Interactive results (中文)](https://islinxu.github.io/Kinesis/jepa-v36.html) · [Paired analysis](./benchmarks/JEPA_V36_PAIRED.md) · [Per-start CSV](./benchmarks/results/v36_paired/paired.csv) · [Original v3.6 study](./benchmarks/JEPA_V36_REPORT.md)

### JEPA v3.5 · 40 LIBERO tasks

OpenServo reached the goal in **37/80** simulated trials and held it for all ten open-gripper steps in **33/80**. The study includes 240 additional ablation and disturbance trials. All three controllers scored 0/16 on instructions held out from template fitting.

| Controller | Starts | First success | Sustained success | Long-horizon sustained |
| --- | --- | ---: | ---: | ---: |
| v3.4 adapted baseline | 38, 47 | 37/80 | 26/80 | 4/20 |
| v3.5 PlacementServo | 38, 47 | 36/80 | 34/80 | 4/20 |
| v3.5 OpenServo | 37, 46 | 37/80 | 33/80 | 3/20 |

Only the first two rows share starts. They use the same adapter beyond the eight original v3.4 tasks. Slower, lower placement improved sustained success by 10 percentage points in that paired study. The OpenServo results use different starts, so the one-trial gap cannot establish a ranking.

[OpenServo study](./benchmarks/JEPA_V35_REPORT.md) · [Placement and recovery](./benchmarks/JEPA_V35_PAIRED.md) · [40-task CSV](./benchmarks/results/v35/comparison.csv) · [Project page](https://islinxu.github.io/Kinesis/#jepa-v35)

### JEPA v3.4 · Localization and recovery

The full controller reached the LIBERO goal in **23/24** trials and kept it satisfied for ten consecutive open-gripper steps in **18/24**. Five configurations ran on the same eight known tasks and three held-out starts each (120 simulated episodes).

| Controller | First success | Sustained success |
| --- | ---: | ---: |
| v3.3 fixed / adaptive | 5/24 · 4/24 | Not measured |
| v3.4 full | **23/24** | **18/24** |
| v3.4 coarse localization | 16/24 | 15/24 |
| v3.4 without retries | 18/24 | 13/24 |

The versions used different starts, inputs and time limits. Counting only successes before the earlier deadlines gives **21/24** for v3.4. This is a timing check on the new trials. Only the comparisons within v3.4 use matched starts.

[Protocol and results](./benchmarks/JEPA_V34_REPORT.md) · [Per-task counts](./benchmarks/results/v34/comparison.csv) · [Interactive project page](https://islinxu.github.io/Kinesis/#jepa-v34)

### Runtime and research updates

- **Control and vision timing**. Hover over the Studio frequency badge to inspect cycle timing, or read `control_timing` and `control_seq` from `GET /v1/state`. The [architecture guide](./ARCHITECTURE.md) covers camera alignment, Franka feedback and link loss.
- **Defaults**. The repository includes JEPA v2 weights. Simulation-only visual MPC reranking defaults to off (`visual_mpc_weight = 0.0`). The recorder renders 30 frames per simulated second. Studio measures live control frequency separately.
- **Simulation experiments**. Follow the [seven-domain evaluation](./benchmarks/JEPA_V3_REPORT.md), [action contrast study](./benchmarks/JEPA_V3_CONTRAST_REPORT.md), [v3.1 closed-loop control](./benchmarks/JEPA_V31_REPORT.md), [v3.2 contact feedback](./benchmarks/JEPA_V32_REPORT.md) and [v3.3 recovery experiments](./benchmarks/run_v33.py). All 8 trained JEPA checkpoints (v2, v3, v3.1, v3.2, v3.3, and M0–M2 ablations) are hosted publicly in the [Hugging Face Model Zoo](#-hugging-face-jepa-model-zoo); raw training datasets remain separate local inputs.

The [v3.3 paired evaluation](./benchmarks/JEPA_V33_REPORT.md) covers eight tasks with three initial states each. Fixed gating completed 5/24 episodes and the direct policy completed 3/24. Adaptive gating completed 4/24 with or without recovery, with identical [per-episode outcomes](./benchmarks/results/v33/paired.csv).


---

## ✨ Visual Showcase

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/studio_overview.png" alt="Kinesis 3D PBR Studio Overview" />
      <br />
      <sub><b>HDRI PBR 3D Embodied Studio</b>: 7-DOF Franka Panda + 5-Finger Dexterous Hand + 15-DOF NVIDIA Microduck + Unitree Go2 + ZED 2i dual-view optical workspace</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/assets/dexhand_microduck_closeup.png" alt="Dexterous Hand and NVIDIA Microduck Closeup" />
      <br />
      <sub><b>Zero-Clipping 5-Finger Dexterous Hand × NVIDIA Microduck</b>: 9 semantic gestures with per-finger force feedback alongside bipedal gait, gaze tracking, and bidirectional step-aside</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/unitree_go2_hero.png" alt="Official Unitree Go2 12-DOF CAD and Microduck" />
      <br />
      <sub><b>Official Unitree Go2 12-DOF CAD (196k tris, BSD-3-Clause) × Microduck</b>: embossed <code>Unitree / 02</code> chassis, 4D LiDAR L1 dome, analytical 3-DOF leg IK, paw-wave greeting &amp; SDK2 DDS-UDP HIL bridge</sub>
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

| Pillar | Capabilities & Verified Metrics | Key Modules |
| :--- | :--- | :--- |
| **🎙️ Omni Full-Duplex Voice I/O** | **`25/26 (96.2%)`** live `/ws` voice benchmark: **`Earlybird-29M`** (16.8 MB 4-bit, 80 ms step) + **`Faster-Whisper`** + 320 ms pre-roll adaptive VAD + self-TTS echo suppression + negation-safe stop guard (`"don't stop"` / `"别停下"`) + `0.36 ms` WS barge-in cancel + local 16 kHz TTS (`/v1/tts`) | [`rua/omni_duplex.py`](./rua/omni_duplex.py)<br/>[`rua/voice_duplex.py`](./rua/voice_duplex.py)<br/>[`rua/earlybird_asr.py`](./rua/earlybird_asr.py) |
| **🧠 Robust Kinesis-JEPA v2** | **EMA + Full-Rank VICReg** + **Roll-JEPA $4\times 4$ BPTT** + **ZT-CTA** + **Latent Coasting** (`5.93M` params, **`4.06 ms` / `246.3 Hz`** MPS): `cos(t+16) = 0.9758`, `EffRank = 24.95` (**5.6×** M1), `Surprise AUC = 0.9976`, unseen opposite-verb **`58.3%`**, and **`0.0 pp`** drop under 20% blackout + noise | [`jepa_lab/models.py`](./jepa_lab/models.py)<br/>[`jepa_lab/train_robust_v2.py`](./jepa_lab/train_robust_v2.py)<br/>[`rua/jepa.py`](./rua/jepa.py) |
| **🛡️ Hardened Control & Perception** | **3D Kalman object tracking** + **anisotropic velocity-aligned ellipsoid CBF** + **bidirectional Microduck step-aside** + **crowded-zone auto-eviction**: noisy-sensor SR **`35.0% → 91.7%`** (`0.0%` crash) and **`0.0%` (`0/100`)** collisions, penetrations & overlaps under 100-round chaos stress | [`rua/agent.py`](./rua/agent.py)<br/>[`rua/grounding.py`](./rua/grounding.py)<br/>[`rua/memory.py`](./rua/memory.py) |
| **⚡ 5/5 On-Device Model Hub** | Runs 100% locally with zero cloud API keys: `facebook/dinov2-small` (MPS `43.5 FPS`), `Kinesis-JEPA v2` (`246 Hz`), `IDEA-Research/grounding-dino-tiny` (172M, `1.02 cm` 3D ray-plane err), `Earlybird-29M` (4-bit), and `Faster-Whisper-tiny` (int8) — plus `/v1/config` hot-swap to any OpenAI-compatible VLM/LLM | [`rua/real_models.py`](./rua/real_models.py)<br/>[`rua/llm_bridge.py`](./rua/llm_bridge.py) |
| **🤖 4-Channel Hardware Bus × 6 Terrains** | Additive 4-channel DAL with concurrent multi-device control, synchronized 4-channel E-Stop, and 6 analytical terrain heightfields $h(x,y)$:<br/>• **Ch-1 Arms**: Franka Panda/FR3 UDP (`:9100`) · LeRobot SO-100 Serial · UR3e/5e TCP<br/>• **Ch-2 DexHands**: Inspire RH56 Modbus-RTU · LEAP 16-DOF Dynamixel 2.0 · Unitree Dex3 (`:9205`)<br/>• **Ch-3 Desktop Bipeds**: **Pollen / NVIDIA Microduck (15-DOF)** UDP & Feetech STS3215 (`:9200`) · Reachy Mini<br/>• **Ch-4 Quadrupeds**: **Unitree Go2 (12-DOF)** & **B2** SDK2/DDS-UDP (`:9215`) | [`rua/real_robots.py`](./rua/real_robots.py)<br/>[`rua/dexterous_hand.py`](./rua/dexterous_hand.py)<br/>[`rua/desktop_robots.py`](./rua/desktop_robots.py)<br/>[`rua/quadruped_robot.py`](./rua/quadruped_robot.py)<br/>[`rua/terrains.py`](./rua/terrains.py) |
| **📷 Sim2Real Dual-View & 99-Task Lab** | WebGL2 HDRI studio + 134k-tri Franka CAD + synchronized `Exo ZED 2i` & `Wrist RealSense D435i` feeds, live WebRTC / USB / RealSense camera switching, and **99 MuJoCo tasks** with browser replay at `/#benchmarks` | [`web/renderer3d.js`](./web/renderer3d.js)<br/>[`rua/real_cameras.py`](./rua/real_cameras.py)<br/>[`web/benchmark_lab.js`](./web/benchmark_lab.js) |

---

## 🏗️ System Architecture

<p align="center">
  <a href="./docs/assets/system_architecture.svg">
    <img src="./docs/assets/system_architecture.png" alt="Figure 1: Kinesis RUA v2 Hierarchical Full-Duplex World-Model Robot-Using Agent Architecture" width="100%" />
  </a>
  <br />
  <sub>
    <i>Lossless vector source: <a href="./docs/assets/system_architecture.svg"><code>docs/assets/system_architecture.svg</code></a> (click diagram to zoom) · Formal specification &amp; Sim2Real roadmap in <a href="./ARCHITECTURE.md"><code>ARCHITECTURE.md</code></a>.</i>
  </sub>
</p>

| Layer | Core Modules | Rate / Latency | Mathematical Role & Control Interfaces |
| :--- | :--- | :---: | :--- |
| **Layer I · Omni Full-Duplex** | `Earlybird-29M` · `Faster-Whisper` · Adaptive VAD · Echo/Negation Guard · Local 16 kHz TTS | `80 ms` step · `0.36 ms` WS cancel (`< 20 ms` SLA) | Routes streaming partial tokens $u_{1:t}$ into `HARD_STOP`, `BARGE_IN`, `READ_ONLY_QA`, or `MULTI_TASK` with sub-20 ms hardware E-Stop bypass |
| **Layer II · Dual-Speed Agent** | System 1 Reflex (3D Kalman + Ellipsoid CBF) · System 2 `EmbodiedGrounder` / HTN-VLM / Auto-Eviction / Verify-Recover · Active Memory $\mathcal{M}_t$ | `< 50 ms` S1 · Async S2 | Decouples reflexive safety & concurrent multi-embodiment control from anaphora/spatial grounding, crowded-zone clearing, and post-condition verification |
| **Layer III · JEPA v2 World Model** | 5/5 On-Device Model Hub (`DINOv2` · `Kinesis-JEPA v2` · `Grounding-DINO` · ASR) · Latent Coasting · SE(3) CEM MPC | `246.3 Hz` (`4.06 ms` MPS) · `25 Hz` MPC | Computes non-collapsing dual-view rollouts $\hat{z}_{t+1:t+16} = P_\phi(z_t, a)$, ZT-CTA goals $z_{\text{goal}} = z_t + \hat{m}(z_t, u)$, surprise $\mathcal{E}_t$, and receding-horizon $a_t^*$ |
| **Layer IV · 4-Channel DAL & Sim2Real** | Ch-1 Arms · Ch-2 DexHands · Ch-3 Microduck · Ch-4 Unitree Go2/B2 · Dual-View RGB-D & 6 Terrains | `50 Hz` HIL UDP (`0.097 ms` RTT) | Dispatches velocity/force/geofence-clamped controls across 4 hardware channels and 6 terrain heightfields $h(x,y)$ with synchronized 4-channel E-Stop |

<details>
<summary><b>📐 View Editable Mermaid Architecture Specification</b></summary>

```mermaid
flowchart TB
    subgraph L1["Layer I · Omni Full-Duplex Voice I/O & Predictive Streaming ASR"]
        ASR["Earlybird-29M (80ms 4-bit) · Faster-Whisper (ZH/EN) · 320ms Pre-Roll VAD"]
        Arb["Negation & Echo-Safe Arbiter: HARD_STOP (<20ms) | BARGE_IN | READ_ONLY_QA | MULTI_TASK"]
        TTS["Local 16 kHz Streaming TTS (/v1/tts) & 0.36ms Barge-In Flush"]
        ASR --> Arb --> TTS
    end

    subgraph L2["Layer II · Dual-Speed Embodied Agent & Active Spatial Memory"]
        S1["System 1 Fast Reflex (<50ms)<br/>3D Kalman Tracker · Ellipsoid CBF · Microduck Step-Aside · Slip Guard"]
        S2["System 2 Grounding, Planning & Verify-Recover (Async)<br/>EmbodiedGrounder · Crowded-Zone Eviction · HTN/VLM · Surprise Reflection"]
        Mem["Active Embodied Memory ℳ_t<br/>3D Object Ledger · Temporal Keyframes · Distilled Safety Priors"]
        S1 <--> S2
        S2 <--> Mem
    end

    subgraph L3["Layer III · Kinesis-JEPA v2 World Model & 5/5 On-Device Model Hub"]
        Hub["On-Device Model Hub (Apple MPS / CUDA / CPU)<br/>DINOv2-small · Kinesis-JEPA v2 (4.06ms) · Grounding-DINO · Earlybird-29M · Faster-Whisper"]
        MPC["EMA+VICReg Encoder → Roll-JEPA 4×4 BPTT + ZT-CTA + Latent Coasting<br/>SE(3) CEM MPC (K=64, H=8) + Visual Surprise ℰ_t Safety Gate (AUC 0.9976)"]
        Hub --> MPC
    end

    subgraph L4["Layer IV · 4-Channel Multi-Embodiment DAL & 6-Terrain Sim2Real"]
        Ch1["Ch-1 Robotic Arms<br/>Franka 7-DOF · SO-100 · UR5e (:9100)"]
        Ch2["Ch-2 Dexterous Hands<br/>Inspire RH56 · LEAP 16-DOF · Dex3 (:9205)"]
        Ch3["Ch-3 Desktop Bipeds<br/>Pollen/NVIDIA Microduck 15-DOF · Reachy (:9200)"]
        Ch4["Ch-4 Quadrupeds<br/>Unitree Go2 12-DOF · B2 SDK2/DDS (:9215)"]
        Cam["Dual-View Vision & 6 Physics Terrains h(x,y)<br/>HDRI WebGL2 · WebRTC · OpenCV · RealSense D435i"]
    end

    L1 -->|"Intent Stream u_{1:t}"| L2
    L2 -->|"Skill Goal (z_goal, u, constraints)"| L3
    L3 -->|"Clamped Action a_t*"| L4
    L4 -.->|"Closed-Loop Sensory State o_t & Surprise ℰ_t (25 Hz)"| L3
    L4 -.->|"State Feedback"| L1
    L1 == "Synchronized 4-Channel E-Stop (<20ms)" ==> L4
```

</details>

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
| **Official LIBERO (strict vision+proprio control)** | 40 BDDL tasks | Legacy state-assisted result excluded | **Rerun required** | — | The new controller rejects BDDL goals and MuJoCo object coordinates |

> The historical aggregate included a state-assisted LIBERO controller. The 40 LIBERO tasks still need a rerun under the strict vision and proprioception protocol before an overall success rate can be reported.

### 2. Adversarial & Noisy-Sensor Monte Carlo Stress Benchmark (3-Stage Progression)

Evaluated with a **100% byte-for-byte unchanged harness** ([`benchmarks/run_adversarial_stress_bench.py`](./benchmarks/run_adversarial_stress_bench.py), `seed = 20261219`) and **18/18 (100.0%)** zero-regression on [`benchmarks/run_rua_agent_bench.py`](./benchmarks/run_rua_agent_bench.py) (full analysis in [`benchmarks/ADVERSARIAL_STRESS_REPORT.md`](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)):

| Stress Pillar / Metric | Baseline | Round 1 (P0–P2) | Round 2 (Final) | Total Delta | Engineering Root Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Pillar 1 · Noisy Sensor Avg SR ($\sigma = 1.5\text{–}3.5\text{ cm}$)** | `35.0%` | `80.0%` | **`91.7%`** | **+56.7 pp** | `L3 10% → 90%` (**9×**); `0.0%` obs penetration & fragile drop |
| **Pillar 1 · Hard-Dropout `KeyError` Crash Rate** | `40%–90%` | `0.0%` | **`0.0%`** | **-90.0 pp** | 3D Kalman object tracking + occlusion persistence |
| **Pillar 2 · 32 OOD Colloquial (Local → DeepSeek V4.1-Flash)** | `18.8%` (`6/32`) | `25.0%` (`8/32` Local) | **`62.5%` (`20/32` DeepSeek)** | **2.5× (+43.7 pp)** | `parse_misses=0`, `hallucinated_acts=0`; live multimodal + duplex suite **`6/6 (100%)`** |
| **Pillar 3 · 100-Round Chaos Strict SR (RawGoal)** | `33.0%` (`82%`) | `61.0%` (`69%`) | **`71.0%` (`79%`)** | **+38.0 pp** | `A 100%`, `B 80%` (`RawGoal 100%`), `C 80%`, `D 0→24%` |
| **Pillar 3 · Arm ↔ Microduck Collision (`duck_col`)** | `22.0%` (`44%` C/D) | `0.0%` | **`0.0%` (`0/100`)** | **-22.0 pp** | Live Microduck dynamic obstacle in JEPA MPC + step-aside |
| **Pillar 3 · High-Speed Obs Penetration (`obs_pen`)** | `21.0%` (`72%` D) | `4.0%` | **`0.0%` (`0/100`)** | **-21.0 pp** | Anisotropic velocity-aligned ellipsoid CBF + sideways dodge |
| **Pillar 3 · Crowded-Zone Overlap (`crowd_ov`)** | `31.0%` (`96%` B) | `0.0%` | **`0.0%` (`0/100`)** | **-31.0 pp** | Two-pass interior free-slot search + `evict_from_zone` |
| **Pillar 4A · Vision-based Grounding-DINO (0 3D Coords)** | `100%` / `83.3%` | `100%` / `83.3%` | **`100%` / `83.3%`** | `0.0 pp` | `1.02 cm` clean / `1.53 cm` corrupted 3D ray-plane err |
| **Pillar 4B · Vision+Proprio JEPA v2 LIBERO (Clean / Corrupt)** | `25.0%` / `0.0%` | `25.0%` / `0.0%` | **`37.5%` / `37.5%`** | **+37.5 pp** | **Matches clean vision (`0.0 pp` drop)** under 20% blackout + $\sigma=18$ noise |

### 3. Kinesis-JEPA v2 Controlled 4-Model Ablation & Domain-Randomized Robust Retraining

Evaluated with **zero privileged 3D object coordinates** on real MuJoCo LIBERO dual-view RGB streams (strictly disjoint eval init states `3, 9`; full reports in [`benchmarks/JEPA_ABLATION_REPORT.md`](./benchmarks/JEPA_ABLATION_REPORT.md) and [`benchmarks/ADVERSARIAL_STRESS_REPORT.md`](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)):

| Model | Params | `cos(t+16)` ↑ | `rel_L2(t+16)` ↓ | `EffRank` ↑ | Val Act MAE ↓ | Surprise ROC-AUC ↑ | Verb Reversal ↑ | Clean / Corrupt LIBERO ↑ | MPS Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0 · Kinesis Online Linear** | `0.36M` | `0.5625` | `1.5841` | `24.60` *(fixed)* | `0.1840` | `0.7517` | `0.0%` | `0.0%` / `0.0%` | `1.29 ms` |
| **M1 · Roll-JEPA** (`4×4` BPTT · no EMA) | `2.84M` | `0.9561` | `0.2698` | `4.48` ⚠️ | `0.1190` | `0.9756` | `0.0%` | `12.5%` / — | `3.00 ms` |
| **M2 · OpenSolved-JEPA** (ZT-CTA) | `4.53M` | `0.8837` | `0.4561` | `7.01` | `0.1325` | `0.9601` | `16.7%` | `0.0%` / — | `7.61 ms` |
| **M3 · Kinesis-JEPA v2** *(Initial)* | `5.93M` | `0.9751` | `0.1692` | `19.87` | `0.0994` | `0.9224` | `50.0%` | `25.0%` / `0.0%` | `4.06 ms` |
| **M3 · Kinesis-JEPA v2 Robust (Promoted ★)** | **`5.93M`** | **`0.9758` ★** | **`0.1213` ★** | **`24.95` ★ (5.6× M1)** | **`0.0750` ★** | **`0.9976` ★** | **`58.3%` ★** | **`37.5%` / `37.5%` ★** | **`4.06 ms` (`246 Hz`)** |

### 4. Full-Duplex Voice Input & Output Verification (`25/26 = 96.2%`)

Verified live over real 16 kHz PCM audio and WebSocket `/ws` ([`benchmarks/VOICE_DUPLEX_REPORT.md`](./benchmarks/VOICE_DUPLEX_REPORT.md)):
- **V1 Acoustic Adaptive VAD (`5/5`)**: 320 ms pre-roll ring buffer (zero onset clipping), dynamic noise floor, click rejection, `80 ms` human barge-in through speaker bleed, and smart endpointing (`-320 ms`).
- **V2 Live `/ws` Streaming ASR (`5/6`)**: `Earlybird-29M` EN (`24.1 ms/80 ms` step) + `Faster-Whisper` ZH + server-side continuous raw PCM16 auto-VAD.
- **V3 Negation & Acoustic Echo Guard (`5/5`)**: protects `"don't stop"` / `"别停下手里的活"` (`0.09 ms`), suppresses lookahead stop-word hallucinations, and blocks self-TTS acoustic echo loops.
- **V4 Full-Duplex Barge-In (`4/4`)**: **`0.36 ms` WS RTT** (`0.003 ms` backend TTS cancel), stale `gen_id` race immunity, and ambient-speech politeness deferral.
- **V5–V6 Concurrent Q&A & Local 16 kHz TTS (`6/6`)**: undisturbed mid-task Q&A, cross-embodiment voice multiplexing, `/v1/tts` LRU warm cache (`0.01 ms`), WebAudio WS push, and `4/4` ASR acoustic round-trip intelligibility.

### 5. Built-in 5-Suite System & Agent Regression Benchmarks

Full metrics in [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md):
- **RUA Agent 18-Scenario Regression**: **`18/18 (100.0%)`** (`benchmarks/run_rua_agent_bench.py`)
- **LIBERO-Style Manipulation & Dynamic Obstacle Ablation**: `10/10 (100%)`, `11.0 mm` mean error, `+36.1 mm` min obstacle clearance (`0` intrusions)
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
- **🦾 3D Embodied Studio**: `http://127.0.0.1:8790` — Dual-View PBR workspace, full-duplex voice barge-in, 5-finger Dexterous Hand, NVIDIA Microduck, Unitree Go2, 6 terrains, and live hardware connections
- **📊 Online Benchmark Workbench**: `http://127.0.0.1:8790/#benchmarks` — Live execution & 3D trajectory replay for all 99 official MuJoCo tasks plus the **4-Model JEPA v2 Ablation Dashboard & Interactive ZT-CTA Probe**

> **Note**: Open-source Hugging Face models (`facebook/dinov2-small`, `IDEA-Research/grounding-dino-tiny`, `sahilmahendrakar/Earlybird-29M`, `Systran/faster-whisper-tiny`) cache locally automatically on first run. The promoted robust `jepa_lab/checkpoints/kinesis_jepa_v2.pt` checkpoint is bundled directly in the repository and hot-loads on startup.

### 3. Run Verification & Benchmarks

```bash
# End-to-end regression suite (JEPA MPC, Omni Full-Duplex, HTTP/WS, HIL, 5 models, 4-channel multi-embodiment)
python3 tests/verify_rua.py
python3 benchmarks/run_rua_agent_bench.py

# Built-in 5-suite system benchmarks & full-duplex voice I/O benchmark
python3 benchmarks/run_benchmarks.py
python3 benchmarks/run_voice_duplex_bench.py

# Adversarial & Noisy-Sensor Monte Carlo Stress Benchmark (4 pillars, unchanged harness)
python3 benchmarks/run_adversarial_stress_bench.py --workers 8

# (Optional) Full 99-task official MuJoCo suite (requires mujoco, gymnasium-robotics, metaworld, robosuite, LIBERO)
python3 benchmarks/official/run_full_official_benchmarks.py --suites all
```

---

## 🦾 Multi-Embodiment Hardware Bus & Sim2Real

Kinesis ships with **4 standalone Hardware-in-the-Loop (HIL) UDP protocol bridges** for local verification alongside physical Serial/RS485/TCP/DDS drivers, all sharing velocity/force guardrails and synchronized **4-channel hardware E-Stop** (see [`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)):

```bash
# Terminal 1: Ch-1 Franka Emika Panda / FR3 7-DOF Arm HIL Bridge (udp://127.0.0.1:9100)
python3 tools/hil_robot_bridge.py --host 127.0.0.1 --port 9100

# Terminal 2: Ch-2 5-Finger Dexterous Hand (Inspire RH56 / LEAP / Dex3) HIL Bridge (udp://127.0.0.1:9205)
python3 tools/hil_dexhand_bridge.py --host 127.0.0.1 --port 9205

# Terminal 3: Ch-3 Pollen / NVIDIA Microduck 15-DOF Desktop Biped HIL Bridge (udp://127.0.0.1:9200)
python3 tools/hil_microduck_bridge.py --host 127.0.0.1 --port 9200

# Terminal 4: Ch-4 Unitree Go2 / B2 12-DOF Quadruped SDK2/DDS HIL Bridge (udp://127.0.0.1:9215)
python3 tools/hil_unitree_bridge.py --host 127.0.0.1 --port 9215
```

From the Studio's **Real Models & Hardware** panel, connect to any of the 4 HIL bridges or switch to physical hardware drivers (LeRobot SO-100, UR5e TCP, Inspire RH56 RS485 Modbus-RTU, LEAP Hand Dynamixel 2.0, Open Duck Mini Feetech STS3215, Unitree SDK2) as well as live browser WebRTC, OpenCV USB/RTSP, or Intel RealSense D435i cameras.

---

## 🤗 Hugging Face JEPA Model Zoo

All 8 trained **Kinesis-JEPA** model repositories (flagship `v2`, cross-embodiment 7-domain `v3`, closed-loop control `v3.1` / `v3.2` / `v3.3`, and the controlled 4-model ablation suite `M0`–`M2`) are publicly available on [Hugging Face (`gatilin`)](https://huggingface.co/gatilin) in both native **PyTorch (`.pt`)** and **`Safetensors` (`model.safetensors`)** formats with full `config.json` and Model Cards:

| Model Repository | Generation / Role | Params | Direct Download | Key Verified Highlights |
| :--- | :--- | :---: | :---: | :--- |
| [**`gatilin/Kinesis-JEPA-v2`**](https://huggingface.co/gatilin/Kinesis-JEPA-v2) | **Flagship Production (M3 Robust)** | `5.93M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v2/resolve/main/kinesis_jepa_v2.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v2/resolve/main/model.safetensors) | `cos(t+16)=0.9758` · `EffRank=24.95` · `Surprise AUC=0.9976` · `37.5%` LIBERO SR (`0.0 pp` drop under 20% blackout + noise); includes `variants/m3_kinesis_jepa_v2_clean.pt` |
| [**`gatilin/Kinesis-JEPA-v3`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3) | **Cross-Embodiment Sim+Real (v3)** | `11.76M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3/resolve/main/v3_contrast.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3/resolve/main/model.safetensors) | `78,893` frames across 4 real-robot (DROID/BUDS/xArm/Taco) + 3 sim domains; Real `EffRank=18.90`, `74.3%` 16-step action win rate; includes `v3_candidate.pt` & `v3_control.pt` |
| [**`gatilin/Kinesis-JEPA-v3.1`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3.1) | **4-Tick Feedback Control (v3.1)** | `12.52M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.1/resolve/main/v31.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.1/resolve/main/model.safetensors) | Frozen `v3_contrast` + `0.76M` `ControlHeads`; `3.28 mm` 4-tick EEF error · `1.48 mm` aperture MAE · `98.9%` inverse grip acc |
| [**`gatilin/Kinesis-JEPA-v3.2`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3.2) | **Contact DAgger & Ensemble MPC** | `0.33M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.2/resolve/main/v32.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.2/resolve/main/model.safetensors) | Tactile residual policy + 3-head ensemble world model atop frozen `v3.1`; `4/24 (16.7%)` paired LIBERO MPC, `15/27` post-contact lifts |
| [**`gatilin/Kinesis-JEPA-v3.3`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3.3) | **7-Phase & Object-Dynamics MPC** | `0.46M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.3/resolve/main/v33.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.3/resolve/main/model.safetensors) | 2-round DAgger 7-phase estimator + contact-scaled 3-head object dynamics (`5/24` fixed-gate LIBERO); includes `variants/v33_round1.pt` |
| [**`gatilin/Kinesis-JEPA-M1-RollJEPA`**](https://huggingface.co/gatilin/Kinesis-JEPA-M1-RollJEPA) | Controlled Ablation (`M1`) | `2.84M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-M1-RollJEPA/resolve/main/m1_roll_jepa.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-M1-RollJEPA/resolve/main/model.safetensors) | Temporally factorized `h=4×4` BPTT without EMA/VICReg (`Surprise AUC=0.9756`, `EffRank=4.48`, `12.5%` LIBERO SR) |
| [**`gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA`**](https://huggingface.co/gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA) | Controlled Ablation (`M2`) | `4.53M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA/resolve/main/m2_open_solved_ztcta.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA/resolve/main/model.safetensors) | Zero-Template Centered Tangent Alignment (`ZT-CTA`) + 4-Slot Intent Actor + 1-step predictor (`16.7%` unseen verb reversal) |
| [**`gatilin/Kinesis-JEPA-M0-OnlineLinear`**](https://huggingface.co/gatilin/Kinesis-JEPA-M0-OnlineLinear) | Controlled Ablation (`M0`) | `0.36M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-M0-OnlineLinear/resolve/main/m0_online_linear.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-M0-OnlineLinear/resolve/main/model.safetensors) | Fixed semi-orthogonal QR encoder + 1-step linear visual transition baseline (`1.29 ms` / `775 Hz` MPS) |

```python
import torch
from huggingface_hub import hf_hub_download
from jepa_lab.models import KinesisJEPAv2

ckpt_path = hf_hub_download(repo_id="gatilin/Kinesis-JEPA-v2", filename="kinesis_jepa_v2.pt")
blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
model = KinesisJEPAv2(stats=blob["stats"]).eval()
model.load_state_dict(blob["state_dict"], strict=True)
```

---

## 🧪 Kinesis-JEPA v2 Ablation & Robust Training

Reproduce the 4-model controlled ablation (`M0 Linear` / `M1 Roll-JEPA` / `M2 OpenSolved ZT-CTA` / `M3 Kinesis-JEPA v2`) and domain-randomized blackout-resilient retraining:

```bash
# 1. Collect dual-view MuJoCo LIBERO + bidirectional verb-displacement dataset
python3 jepa_lab/dataset.py

# 2. Train & evaluate all 4 models on MPS/CUDA
python3 jepa_lab/train_and_eval.py

# 3. Domain-randomized visual-invariance robust retraining (strictly disjoint train init states)
python3 jepa_lab/train_robust_v2.py --epochs=45
```

---

## 🎬 Code2Video v3 & Live Workbench Recorder

On macOS with Google Chrome, the Daniel voice and at least three cached benchmark trajectories, run the following after installing the project dependencies.

```bash
# 1. Record 4 live 3D Studio & /#benchmarks clips via Chrome Metal WebGL2 + CDP
python3 -m pip install playwright imageio-ffmpeg scipy
python3 -m tools.code2video.record_workbench

# 2. Edit recordings and mix narration (macOS, Daniel voice)
python3 -m tools.code2video.pipeline_v3 --crf 18
python3 -m tools.code2video.check_motion docs/assets/kinesis_workbench_demo.mp4
```

---

## 📡 REST & WebSocket API Reference

| Endpoint | Method | Description |
| :--- | :---: | :--- |
| `/ws` | `WS` | 25 Hz live state telemetry, streaming `Earlybird-29M` PCM audio chunks, barge-in voice control, WebAudio TTS push, and 4-channel hardware commands |
| `/v1/state` · `/v1/skills` | `GET` | Full multi-embodiment / JEPA / spatial-memory snapshot and registered embodied skills |
| `/v1/config` | `GET/POST` | Hot-swap between local zero-key planner and external OpenAI-compatible VLM/LLM; tune JEPA MPC & voice duplex params live |
| `/v1/models` · `/v1/models/load` | `GET/POST` | Inspect status and on-demand load all 5/5 local foundation models |
| `/v1/vision/frame` · `/v1/vision/detect` | `POST` | Live DINOv2 + Kinesis-JEPA v2 dual-view surprise inference & Grounding-DINO open-vocab detection |
| `/v1/jepa/benchmark` · `/v1/jepa/predict` | `GET/POST` | Retrieve 4-model ablation metrics & run live ZT-CTA verb-tangent probe + 16-step rollout |
| `/v1/asr` · `/v1/tts` | `POST` | Unified local ASR router (`Earlybird-29M` / `Faster-Whisper`) & local 16 kHz ZH/EN TTS with LRU cache |
| `/v1/hardware` · `/v1/hardware/{robot,dexhand,desktop_robot,quadruped,camera}` | `GET/POST` | Scan and hot-connect 4-channel hardware drivers and physical cameras |
| `/v1/dexhand/{state,command}` · `/v1/desktop_robot/{state,command}` · `/v1/quadruped/{state,command}` | `GET/POST` | Concurrent telemetry readback and control for Dexterous Hands, Microduck & Unitree Go2 |
| `/v1/terrain` | `GET/POST` | Switch across the 6 analytically synchronized real-world physics terrains $h(x, y)$ |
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
│   ├── voice_duplex.py             # Layer 1 · Adaptive 320ms VAD, negation gate & echo suppression
│   ├── earlybird_asr.py            # Layer 1 · Earlybird-29M 4-bit 80ms predictive streaming ASR
│   ├── agent.py & grounding.py & memory.py   # Layer 2 · Dual-speed planner, Kalman/CBF & 3D memory
│   ├── llm_bridge.py               # Layer 2 · Zero-dependency OpenAI-compatible hot-swap client
│   ├── jepa.py & real_models.py    # Layer 3 · JEPA CEM MPC & 5/5 local foundation model hub
│   ├── embodiment.py & franka_kinematics.py  # Layer 4 · 7-DOF Franka analytic IK & physics
│   ├── real_robots.py & real_cameras.py      # Layer 4 · Ch-1 Arm & dual-view real camera drivers
│   ├── dexterous_hand.py           # Layer 4 · Ch-2 Inspire RH56 / LEAP / Dex3 dexterous hand drivers
│   ├── desktop_robots.py           # Layer 4 · Ch-3 Pollen/NVIDIA Microduck & Reachy Mini drivers
│   ├── quadruped_robot.py & terrains.py      # Layer 4 · Ch-4 Unitree Go2/B2 & 6 physics terrains h(x,y)
│   └── runtime.py & ws_server.py & benchmark_manager.py
├── jepa_lab/                       # Kinesis-JEPA v2 comparative ablation & robust training suite
│   ├── dataset.py                  # Dual-view MuJoCo LIBERO + bidirectional verb dataset builder
│   ├── models.py                   # M0 Linear / M1 Roll-JEPA / M2 ZT-CTA / M3 Kinesis-JEPA v2 + Coasting
│   ├── train_and_eval.py           # 4-model MPS training + vision+proprio closed-loop LIBERO eval
│   ├── train_robust_v2.py          # Domain-randomized visual-invariance robust trainer
│   └── checkpoints/kinesis_jepa_v2.pt  # Promoted robust checkpoint (5.93M, MPS 4.06ms, AUC 0.9976)
├── web/                            # HDRI PBR 3D Sim2Real Studio & Online Benchmark Lab UI
│   ├── index.html & style.css & app.js
│   ├── renderer3d.js               # Three.js WebGL2 PBR (Franka + DexHand + Microduck + Go2 + 6 Terrains)
│   ├── benchmark_lab.js            # 99-task replay inspector & JEPA v2 ablation probe UI
│   ├── assets/                     # Official Franka, Microduck & Unitree Go2 CAD meshes + HDRI maps
│   └── vendor/                     # Bundled offline Three.js modules
├── tools/                          # 4-channel HIL UDP bridges & Code2Video demo generator
│   ├── hil_{robot,dexhand,microduck,unitree}_bridge.py
│   └── code2video/                 # Planner -> Coder -> Visual Critic 1080p demo synthesizer
├── benchmarks/                     # Official 99-task MuJoCo, Adversarial Stress, Voice Duplex & 5-suite harnesses
├── tests/verify_rua.py             # End-to-end automated verification suite
└── docs/                           # GitHub Pages homepage (index.html), specs & visual/video assets
```

---

## 📚 Documentation

- [Project Homepage (`docs/index.html` → GitHub Pages)](https://islinxu.github.io/Kinesis/)
- [Hugging Face JEPA Model Zoo (`gatilin/Kinesis-JEPA-*`, 8 Models)](https://huggingface.co/gatilin)
- [System Architecture (`ARCHITECTURE.md`)](./ARCHITECTURE.md)
- [Adversarial & Noisy-Sensor Monte Carlo Stress Report (`benchmarks/ADVERSARIAL_STRESS_REPORT.md`)](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)
- [Full-Duplex Voice Input & Output Verification Report (`benchmarks/VOICE_DUPLEX_REPORT.md`)](./benchmarks/VOICE_DUPLEX_REPORT.md)
- [Official 99-Task MuJoCo Benchmark Report (`benchmarks/OFFICIAL_BENCHMARK_REPORT.md`)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
- [Kinesis-JEPA v2 Controlled Ablation & Training Report (`benchmarks/JEPA_ABLATION_REPORT.md`)](./benchmarks/JEPA_ABLATION_REPORT.md)
- [Multi-Embodiment Integration Spec (`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)
- [Built-in 5-Suite Quantitative Benchmark Report (`benchmarks/BENCHMARK_REPORT.md`)](./benchmarks/BENCHMARK_REPORT.md)

---

## 📝 Citation

If you find **Kinesis** useful in your research or robotics engineering, please consider citing:

```bibtex
@software{kinesis2026,
  title   = {Kinesis: Real-Time Full-Duplex World-Model Robot-Using Agent (RUA)},
  author  = {LinXu},
  year    = {2026},
  url     = {https://github.com/isLinXu/Kinesis},
  license = {Apache-2.0}
}
```

---

## 📄 License

Released under the [Apache License 2.0](./LICENSE).


