# Kinesis: 面向具身智能的实时全双工世界模型机器人智能体架构设计

工程实现与复现指南 · [第一阶段执行与验证](docs/KINESIS_PHASE1_ZH.md) · [第二阶段统一状态、技能引擎与回合检查器](docs/KINESIS_PHASE2_ZH.md) · [第三阶段三维复盘与闭环恢复](docs/KINESIS_PHASE3_ZH.md) · [第四阶段相机反馈、多目标任务与迁移检查](docs/KINESIS_PHASE4_ZH.md) · [第五阶段相机标定与闭环验收](docs/KINESIS_PHASE5_ZH.md) · [第六阶段接触仿真、RGB-D 与失败复用](docs/KINESIS_PHASE6_ZH.md) · [第七阶段统一 Panda 仿真、多物体感知与策略评估](docs/KINESIS_PHASE7_ZH.md) · [第八阶段视觉自主抓放与世界模型校准](docs/KINESIS_PHASE8_ZH.md) · [第九阶段多步 MPC、持续跟踪与长期经验](docs/KINESIS_PHASE9_ZH.md) · [第十阶段物体动力学、风险 MPC 与多视角回放](docs/KINESIS_PHASE10_ZH.md) · [第十一阶段接触动力学与失败经验复用](docs/KINESIS_PHASE11_ZH.md) · [第十二阶段多步接触、堆叠取件与任务恢复](docs/KINESIS_PHASE12_ZH.md) · [第十三阶段任务图规划与自主技能发现](docs/KINESIS_PHASE13_ZH.md) · [第十四阶段空间推理、多目标重排与持续技能学习](docs/KINESIS_PHASE14_ZH.md) · [第十五阶段中文任务、双支撑与运动中视觉修正](docs/KINESIS_PHASE15_ZH.md) · [第十六阶段视觉语言动作策略、点云抓取与动态避障](docs/KINESIS_PHASE16_ZH.md) · [第十七阶段多模态模型、斜面抓取与离线策略学习](docs/KINESIS_PHASE17_ZH.md) · [第十八阶段多任务示范、全程策略与异形抓取](docs/KINESIS_PHASE18_ZH.md) · [第十九阶段接触示范、神经策略与非凸抓取](docs/KINESIS_PHASE19_ZH.md) · [第二十阶段视觉动作策略与自主排序](docs/KINESIS_PHASE20_ZH.md) · [第二十一阶段实机示范学习与三维遮挡恢复](docs/KINESIS_PHASE21_ZH.md) · [第二十二阶段跨机器人策略、三维抓取与迁移对照](docs/KINESIS_PHASE22_ZH.md) · [第二十三阶段跨机器人动作对齐与六自由度纠偏](docs/KINESIS_PHASE23_ZH.md) · [第二十四阶段视觉细节、迁移对照与独立评估](docs/KINESIS_PHASE24_ZH.md) · [第二十五阶段多尺度视觉、RGB-D 联合学习与少样本适配](docs/KINESIS_PHASE25_ZH.md) · [第二十六阶段同步示范、三维不确定性与跨机器人评测](docs/KINESIS_PHASE26_ZH.md) · [第二十七阶段传感器校准、动作适配与跨引擎闭环](docs/KINESIS_PHASE27_ZH.md) · [第二十八阶段六自由度视觉闭环、长尾评测与采集审核](docs/KINESIS_PHASE28_ZH.md)

## 1. RUA（Robot-Using Agent）的形式化定义

> **Kinesis** 是面向连续物理时空、部分可观测多视角感知与多具身硬件协同的**实时全双工具身机器人智能体（Robot-Using Agent, RUA）**，统一融合了 **Omni 全双工流式交互（含 Earlybird-29M 80ms 预测式 ASR）**、**Kinesis-JEPA v2 潜在空间世界模型（EMA + VICReg + Roll-JEPA 4×4 BPTT + ZT-CTA 切空间）**、**双速具身智能体与时空记忆**，以及**面向 7-DOF 机械臂 / 5 指灵巧手 / NVIDIA Microduck 桌面机器人的三通道统一设备抽象层（DAL）**。

在每一控制周期 $t$（25–30 Hz），给定多视角感知 $o_t = (I^{\text{exo}}_t, I^{\text{wrist}}_t, q_t, f_t)$、实时流式语音/语义意图流 $u_{1:t}$ 及历史具身时空记忆 $\mathcal{M}_t$：
1. **双视角视觉与 JEPA v2 潜空间编码**：
   - 冻结视觉主干 `facebook/dinov2-small`（MPS GPU）提取双视角 `896D` 空间语义表征（每视角 `384D CLS + 64D 2D SpatialSoftmax` 关键点）；
   - **`Kinesis-JEPA v2`**（`5.93M` 参数，EMA Target + Full-Rank VICReg 抗坍塌）将其与本体状态映射至非坍塌 256-D 潜在空间 $z_t$（`Effective Rank = 19.87`），结合 32-D 几何潜变量实时计算潜在惊奇度 $\mathcal{E}_t$ 与 ZT-CTA 语言切向量 $\hat{m}(z_t, u) \Rightarrow z_{\text{goal}} = z_t + \hat{m}$；
2. **双速意图与多具身仲裁**：
   - **System 1 快通道（`< 50 ms`）**：基于 `Earlybird-29M`（80 ms 流式步长，句中 `0.40 s` 预触发）与 `Faster-Whisper` 执行半句急停（三端硬件同步联锁）、防跌落保持、方向微调、并发只读问答，以及灵巧手/小黄鸭并发动作路由（不打断机械臂主任务）；
   - **System 2 慢通道（Async）**：维护分层技能栈 $G_t$、开放词视觉定位（`Grounding-DINO`）与 JEPA 惊奇度反思重规划；
3. **潜在空间 MPC 与时间分解滚动推演**：
   - 通过动作条件预测器 $P_\phi(z_t, a_t)$ 与 6-DOF SE(3) CEM MPC（$K=64, H=8$）以及 Roll-JEPA 时间分解 16 步预测器（$h = 4 \times 4$）在潜空间推演轨迹：
   $$a_t^* = \arg\min_{a_{t:t+H-1}} \Big[ \lambda_s \overline{\| \hat{z}_{t+1:t+H} - z_{\text{goal}} \|_2^2} + \| \hat{z}_{t+H} - z_{\text{goal}} \|_2^2 + \lambda_{\text{obs}} C_{\text{safety}}(\hat{z}_{t:t+H}) + \lambda_{\text{smooth}} \sum_{k=0}^{H-1} \| a_{t+k} \|_2^2 \Big]$$
4. **安全护栏与三通道闭环执行**：滚动时域仅下发首步控制量，经由速度限幅、力控上限与桌面电子围栏分发至机械臂、灵巧手与桌面机器人；若遇语音打断或 $\mathcal{E}_t > \tau_{\text{surprise}}$，立即触发安全挂起与闭环恢复。

---

## 2. 从数字智能体向多具身物理场景的关键演进

| 维度 | 传统离散交互智能体 | Kinesis（多具身全双工 RUA） | 核心模块 |
|---|---|---|---|
| **多视角感知** | 单视角静态截图 | 同步双视角（第三人称 Exo ZED 2i + 腕部 RealSense D435i）+ 7-DOF 位姿 + 5 指力反馈 + IMU/ToF | `rua/embodiment.py`, `rua/real_cameras.py` |
| **动作与多具身** | 离散无惯性原子动作 | 7-DOF 机械臂 + 5 指仿生灵巧手（Inspire/LEAP/Dex3）+ 15-DOF NVIDIA Microduck 桌面双足机器人 | `rua/franka_kinematics.py`, `rua/dexterous_hand.py`, `rua/desktop_robots.py` |
| **物理动力学建模** | 无前向世界模型 | **Kinesis-JEPA v2**（EMA+VICReg + Roll-JEPA 4×4 BPTT + ZT-CTA 反义动词切空间）+ SE(3) CEM MPC | `rua/jepa.py`, `jepa_lab/models.py`, `rua/real_models.py` |
| **流式全双工交互** | 半双工串行问答 | **Earlybird-29M 80ms 预测式 ASR** + Faster-Whisper + `< 20 ms` 半句急停 + 并发只读问答与多具身并发控 | `rua/omni_duplex.py`, `rua/earlybird_asr.py` |
| **双速决策闭环** | 单步规划 | **System 1 反射通道**（急停/防滑/微调/QA/并发设备）vs. **System 2 规划通道**（多步技能栈/Grounding-DINO/重规划） | `rua/agent.py`, `rua/llm_bridge.py` |
| **长期时空记忆** | 文本对话窗口 | **Embodied Spatial & Episodic Memory**（物体 3D 轨迹账本、时空关键帧、惊奇度事件、自然语言回溯） | `rua/memory.py` |
| **运行时与验证台** | 静态脚本 | `/v1/config` 热切 + `/v1/jepa/predict` + 25 Hz WebSocket + **99 项官方 MuJoCo 在线可视化评测台** | `rua/ws_server.py`, `rua/benchmark_manager.py`, `web/` |

---

## 3. 四层可运行系统架构

<p align="center">
  <a href="./docs/assets/system_architecture.svg">
    <img src="./docs/assets/system_architecture.png" alt="Figure 1: Kinesis RUA v2 Hierarchical Full-Duplex World-Model Robot-Using Agent Architecture" width="100%" />
  </a>
  <br />
  <sub>
    <i>无损矢量源文件：<a href="./docs/assets/system_architecture.svg"><code>docs/assets/system_architecture.svg</code></a>（高清 2× Retina PNG：<code>docs/assets/system_architecture.png</code>）</i>
  </sub>
</p>

<details>
<summary><b>📐 展开可编辑 Mermaid 架构源码</b></summary>

```mermaid
flowchart TB
    subgraph L1["Layer I · Omni 全双工交互层 (rua/omni_duplex.py, earlybird_asr.py)"]
        ASR["Earlybird-29M (80ms 流式 EN) · Faster-Whisper (ZH/EN) · Text"]
        Arb["Full-Duplex Arbiter: HARD_STOP (<20ms) | BARGE_IN | READ_ONLY_QA | MULTI_TASK"]
        TTS["Streaming TTS Queue & Barge-In Flush"]
        ASR --> Arb --> TTS
    end

    subgraph L2["Layer II · 双速具身智能体与主动时空记忆 (rua/agent.py, grounding.py, memory.py, llm_bridge.py)"]
        S1["System 1 Fast Reflex (<50ms)<br/>急停/防滑 · JEPA 安全微调 · 并发副设备 · 并发问答"]
        S2["System 2 Grounding, Planning & Verify-Recover (Async)<br/>EmbodiedGrounder · HTN/VLM · 前置修复 · 惊奇度反思"]
        Mem["Active Embodied Memory ℳ_t<br/>3D 物体轨迹账本 · 时空关键帧 · 蒸馏安全先验"]
        S1 <--> S2
        S2 <--> Mem
    end

    subgraph L3["Layer III · 世界模型与 5/5 本地基础模型中心 (rua/jepa.py, real_models.py, jepa_lab/)"]
        Hub["Local Model Hub (5/5 On-Device)<br/>DINOv2-small (MPS) · Kinesis-JEPA v2 (MPS, 4.06ms)<br/>Grounding-DINO · Earlybird-29M · Faster-Whisper"]
        MPC["SE(3) CEM MPC (K=64, H=8) + ZT-CTA 目标合成 z_goal = z_t + m̂<br/>实时 Surprise ℰ_t 安全门 + 动态障碍绕行"]
        Hub --> MPC
    end

    subgraph L4["Layer IV · 四通道多具身 DAL 与 6 大地形 Sim2Real (rua/real_*.py, quadruped_robot.py, terrains.py)"]
        Ch1["Ch-1 机械臂<br/>Franka 7-DOF · SO-100 · UR5e (:9100)"]
        Ch2["Ch-2 灵巧手<br/>Inspire RH56 · LEAP 16-DOF · Dex3 (:9205)"]
        Ch3["Ch-3 桌面双足<br/>Pollen/NVIDIA Microduck 15-DOF · Reachy (:9200)"]
        Ch4["Ch-4 四足机器狗<br/>宇树 Unitree Go2 12-DOF · B2 SDK2/DDS (:9215)"]
        Cam["双视角相机与 6 大物理地形 h(x,y)<br/>HDRI WebGL2 · WebRTC · OpenCV · RealSense D435i"]
    end

    L1 -->|"Intent Stream u_{1:t}"| L2
    L2 -->|"Skill Goal (z_goal, u, constraints)"| L3
    L3 -->|"Safety-Clamped Action a_t*"| L4
    L4 -.->|"25 Hz Closed-Loop Sensory State o_t & ℰ_t"| L3
    L4 -.->|"QA State Feedback"| L1
    L1 == "Synchronized 4-Channel Hardware E-Stop (<20ms)" ==> L4
```

</details>

---

## 4. Sim2Real 渐进式部署路径

1. **数字孪生 + 5 大本地基础模型闭环（开箱即用）**：7-DOF Franka Panda + 5 指灵巧手 + NVIDIA Microduck 15-DOF HDRI PBR 场景，自动加载 `DINOv2-small`、`Kinesis-JEPA v2`、`Grounding-DINO`、`Earlybird-29M`、`Faster-Whisper` 五大本地模型，零云端 API Key 即可完整运行。
2. **在线可视化评测与世界模型消融验证**：访问 `http://127.0.0.1:8790/#benchmarks` 在线可视化回放与实时验证 99 项官方 MuJoCo 基准任务及 JEPA v2 四模型消融指标与 ZT-CTA 切空间探针。
3. **真实摄像头与三通道实体硬件热接入**：通过 UI 右侧硬件面板或 `/v1/hardware/*` 无缝切换 WebRTC/OpenCV/RealSense 真机视频流，并经由安全护栏接入 Franka UDP (`:9100`)、Microduck UDP/Feetech 串口 (`:9200`)、灵巧手 Modbus/Dynamixel/UDP (`:9205`)，Layer 1–3 全双工交互、时空记忆与 JEPA 规划零改动复用。

## Control-loop and Franka feedback diagnostics

The Studio frequency badge shows measured Hz. Hover over it for the latest
`control_timing` statistics, also available on GET `/v1/state` and WebSocket
state frames. The rolling window holds 250 samples (10 seconds at 25 Hz) and
resets on runtime start or a target rate change. Percentiles use nearest rank.
Empty distributions are null.

- `period_ms` measures start-to-start wall time, including sleep and scheduling delays.
- `work_ms` measures synchronous work through state publication, excluding sleep
  and asynchronous delivery. `work_overruns` counts samples exceeding the target
  period. A long period with short work can indicate event-loop contention.
- `p100` is the maximum. Broadcasts report completed work through the previous tick.

The bundled Franka UDP bridge advertises `supports_seq` in its pong. A state
must echo the control packet's `seq` within the 20 ms receive budget. Older
bridges can omit this capability and report `unverified`. On a missed reply,
dispatch returns None. The previous telemetry and RTT remain available for
diagnostics. Check `hardware.robot.driver.feedback` before using them.

- `age_ms` is time since the last locally accepted state, not sensor acquisition time.
- `stale` means a failed exchange or more than 250 ms since the last valid state.
  A driver-level success clears its miss counter. A manager fault remains latched until explicit reconnection.
- `max_joint_error_rad` compares the returned seven joint angles with that command's
  target. The local HIL bridge simulates motion. See the feedback policy below.

## Arm observation and loss of communication

The Studio connects in a paused state. Check the selected device, then use
**断点继续** to enable the first observation. The bundled HIL bridge answers
a `feedback_probe` without applying motion. Each subsequent controller tick uses
the most recent accepted observation. In `embodiment.robot.state_source`:

- `franka_feedback` requires a sequence-aware bridge declaring `kinesis_table_m`.
  The table coordinates are metres, joint angles are radians and gripper opening
  is normalized to [0, 1]. Velocity is a finite difference using local receive times.
  The planner, JEPA, memory and state stream share this estimate. Objects, contact,
  force, grasp labels and link visualizations still come from the simulator.
- `simulation` denotes the built-in twin. `mirror` covers older bridges and
  write-only adapters. Sending a command does not confirm its physical execution.
- `waiting` denotes pending feedback. `unavailable` indicates a fault. Coordinates
  in unavailable frames are simulator values for display only.

The manager blocks further motion after one failed exchange (20 ms UDP receive
budget), invalid state, disconnection or stale feedback (250 ms). It requests
a stop, suspends the task and skips online updates during the fault. Inspect
`hardware.robot.fault`. Resetting Studio or resuming a task does not clear the lock.

The bundled UDP simulator checks for 250 ms of silence after the first accepted
packet, including on receive timeouts (25 ms polling). It rejects reordered
commands and prior process session IDs. A stop is latched. After investigating
a fault, restart the local HIL process, reconnect in Studio and explicitly resume.
Selecting simulation disconnects the device. These are software interlocks.
The HIL stop freezes simulated motion only. External controllers must implement
their own watchdog and actuator stop. SO-100 and UR adapters expose write errors
only. Neither their physical position nor a successful physical stop is verified.

Run `python3 -m unittest discover -s tests -p test_control_health.py` for injected
faults and `python3 tests/franka_hil.py` for a localhost UDP exchange.

## JEPA v2 temporal alignment

The runtime keeps 96 control observations in memory. Each contains the monotonic
command and observation times, the control sequence, the source, nine proprioceptive
values and the seven-dimensional transition ending at that observation. Only
simulation and validated table-frame Franka states enter this history. Reset,
arm or camera switches, terrain changes, stops, source changes and control gaps
over 250 ms invalidate previous features and latent predictions.

- Position is the table-frame end effector in metres. Orientation is XYZW from
  Panda forward kinematics, with continuous quaternion signs. Finger joints are
  opposed signed slides in metres. The simulator supplies the slide. The Franka
  adapter estimates it from normalized gripper opening times 40 mm.
- The LIBERO action adapter uses a 50 mm translation scale, a 0.5 rad rotation
  scale and positive close. Rotation is estimated from successive wrist poses.
  Hardware translations use the driver clamp. This mapping does not calibrate
  a physical camera or transform arbitrary robot bases to the training scene.
- Studio sends both views every 320 ms with the same batch and the sequence
  rendered into the canvases. OpenCV and RealSense use the local camera read time
  before JPEG encoding. Browser webcams use server receipt, which includes
  transport latency. These clocks do not measure physical shutter exposure.
- Unstamped views use the last preceding state within 125 ms. Pairing requires
  a common client and batch, at most 80 ms of view and state skew, and matching
  sequences for two rendered views. The newer state anchors the pair. With
  continuous history the previous latent is advanced through up to 16 actions.
  Longer intervals start a new baseline. Multi-step surprise is diagnostic.
  Only a recent single-step pair with Franka feedback and two physical views
  can feed the existing visual anomaly threshold.
- Hover over the Studio model badge or inspect `models.vision_sync` on
  `/v1/state`. The last pair exposes clocks, sequence, age, skew, command-to-state
  delay and replay length. The delay includes local processing and transport.
- POST `/v1/jepa/predict` uses the latest pair by default and returns its
  metadata. An explicit nine-value finite `proprio` override is labeled in the
  response. Missing pairs and samples older than one second are rejected,
  including when a prediction expires while running. The endpoint returns
  recommendations only and does not send motion commands.

Run `python3 -m unittest discover -s tests -p test_vision_sync.py` for alignment
tests. With the local model caches available, run
`.venv-bench/bin/python tests/verify_vision_fusion.py` for CPU replay using
the bundled JPEGs, DINOv2, Grounding-DINO and the v2 checkpoint. Replay uses
a virtual observation clock to test data flow independently of inference speed.

## JEPA v3 candidate and visual MPC

With the seven feature shards under `jepa_lab/data/shards/`, run from the
repository root in the benchmark environment:

```sh
.venv-bench/bin/python -m jepa_lab.train_candidate
.venv-bench/bin/python benchmarks/run_world_mpc.py
KINESIS_JEPA_PROFILE=v3_candidate .venv-bench/bin/python server.py
```

The first command trains an experimental 384-dimensional model from scratch.
It uses four epochs of mixed-domain learning and two of simulation adaptation
with real-data replay. Each epoch defaults to 24 sampled batches of 32. These
are update budgets, not complete passes over the corpus. Increase `--steps`
for longer runs. Evaluation uses the same evenly spaced held-out windows at
initialization and after each stage. The future action loss excludes padding
at episode boundaries. The run writes the latest stage to
`jepa_lab/checkpoints/v3_candidate.pt` (local, Git-ignored) and metrics to
`benchmarks/results/v3_candidate.json`. Keep the checkpoint and report together.
The training CLI is separate from the longer `train_v3.py` production recipe.

The second command checks all validation windows against latent persistence and
actions shifted by half a domain's validation set. It also tests the fusion path
and replays matched CEM decisions. The paired probes translate recorded target
displacements to a shared tabletop start, keep cases moving at least 20 mm,
cap goal length at 200 mm and use identical random seeds in both arms. Progress
measures the commanded first-step reduction in Euclidean distance. The probe
sets hint age to zero before each solve. It does not test wall-clock camera
freshness, simulate contact or measure task success.

The last command selects the candidate explicitly. Its default domain 6 matches
the Kinesis LIBERO feature layout. In Studio settings, set the visual ranking
weight under JEPA to a value in (0, 1]. The default zero leaves the original
planner active. The hot configuration equivalent is
`{"jepa":{"visual_mpc_weight":0.5}}`. Hover over the JEPA score, or inspect
`jepa.visual_mpc` in the state frame to see whether the most recent solve used
a hint and changed the winner.

The vision worker probes positive and negative translations along each axis at
each of four future steps. A second set of perturbations estimates how the
encoder responds to a goal position at fixed image features. The controller
compares predicted changes with the goal direction by cosine similarity. This
is a local approximation, so no neural inference runs in the control loop.
The final CEM iteration may grant a bonus up to 3% of the best original cost,
scaled by the configured weight. Only elite trajectories within that band
with zero collision and boundary penalties are eligible. Physical hardware,
expired hints (250 ms), pose drift over 40 mm, incompatible time steps, short
horizons, degenerate scores and final approach use the baseline. The original
gripper command and downstream CBF checks remain in place.

If the baseline first step reduces goal distance, the visual ranking cannot
replace it with a stationary or retreating step. This check preserves baseline
detours. See the [seven-domain and MPC evaluation](benchmarks/JEPA_V3_REPORT.md).

## JEPA v3 action contrast and MuJoCo evaluation

Start with the seven feature shards and `v3_candidate.pt` described above. Run
from the repository root. The paired simulation also needs the LIBERO BDDL and
init files, `jepa_lab/data/kinesis_jepa_dataset.pt` for split labels, cached
DINOv2-small and Grounding DINO tiny weights and a working offscreen GL context.

```sh
.venv-bench/bin/python -m jepa_lab.train_contrast
.venv-bench/bin/python -m jepa_lab.train_contrast --control
.venv-bench/bin/python -m jepa_lab.eval_contrast
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_contrast_mujoco.py
python3 benchmarks/summarize_contrast.py
```

Both training runs start from the same checkpoint and take 96 updates with
the same sampling and augmentation seeds. The control computes the auxiliary
terms with zero weight to preserve RNG consumption. Each command replaces its
own local checkpoint and metrics. Use `KINESIS_JEPA_PROFILE=v3_contrast` for
explicit runtime selection. The default profile and MPC weight are unchanged.

The runner tests the chunk policy directly with two RGB views, proprioception
and language. It uses domain 4 to match the v3 benchmark, even though the
runtime profile defaults to 6. Every four steps the policy receives fresh
observations. It uses no privileged object poses or MPC corrections. Use
`--models v2 before after` or a subset to resume. Episode logs under
`benchmarks/results/contrast_mujoco/` include the state dictionary digest.
Archive the directory before changing checkpoints or the evaluation setup.
Run the summary only after completing all 40 episodes. See
[the evaluation report](benchmarks/JEPA_V3_CONTRAST_REPORT.md) for limitations.

## JEPA v3.1 LIBERO control

The v3.1 training command freezes `v3_contrast.pt` and fits a shared control
representation on the local 20 Hz domain-4 shard. It requires the local
MuJoCo-collected `sim_libero_human.pt` with episode success labels. Run the
following from the repository root with the same simulation dependencies as v3.

```sh
.venv-bench/bin/python -m jepa_lab.train_v31
.venv-bench/bin/python -m jepa_lab.eval_v31
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v31.py
python3 benchmarks/summarize_v31.py
```

Training writes a separate `jepa_lab/checkpoints/v31.pt` containing the base
weights and specialized heads. The benchmark alternates direct policy and MPC
for each initial state. Both use a four-step action chunk and re-observe after
executing it. The direct policy logs forward predictions for comparison. Only
MPC uses them for selection. The inverse model uses future observations during
training and offline evaluation only. The benchmark has no hardware output.

The simulator records object poses, finger contacts and drawer travel only
after the policy has chosen its action. Keep `benchmarks/results/v31_mujoco.json`
for automatic resume. Archive it before changing the model, protocol or
diagnostics. The summary expects 32 unique episodes. See the
[v3.1 report](benchmarks/JEPA_V31_REPORT.md) for episode-level findings.

## JEPA v3.2 contact feedback and gated MPC

Use the v3.1 simulation environment, local domain-4 shard and original
`jepa_lab/checkpoints/v31.pt`. From the repository root run

```sh
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/collect_v32.py
.venv-bench/bin/python -m jepa_lab.train_v32
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v32.py
python3 -B benchmarks/summarize_v32.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

Collection uses the simulator expert to label the states visited by a mixed
policy and by v3.1 alone. It stores full four-step chunks in
`jepa_lab/data/dagger_v32/`. Only collection queries the expert. The v3.2
controller receives two simulated tactile bits from finger or pad contacts
with external bodies. It never receives object identity, object coordinates,
goal predicates, simulator success or expert phase labels at decision time.

The v3.2 checkpoint is an adapter that requires the original v3.1 weights.
The training script validates the source weight digest and uses a fixed
episode-level calibration split. The runner accepts `--arms v31 actor mpc gated`
or a subset. It resumes from `benchmarks/results/v32/<arm>.json`. Archive
collection and results before changing the corresponding controller,
thresholds, labels or simulator. The summary checks matched states and
complete coverage for every arm. See [the v3.2 report](benchmarks/JEPA_V32_REPORT.md).

## JEPA v3.3 phase and object control

The simulation adapter uses the frozen v3.1 checkpoint and the LIBERO setup
described above. A complete run from the repository root uses these commands.

```sh
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/collect_v33.py 1
.venv-bench/bin/python -m jepa_lab.train_v33 1
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/collect_v33.py 2
.venv-bench/bin/python -m jepa_lab.train_v33 2
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v33.py
python3 -B benchmarks/summarize_v33.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

Round two rolls out the first adapter and trains on the accumulated trajectories.
Local files live in `jepa_lab/data/dagger_v33/` and
`jepa_lab/checkpoints/{v33_round1,v33}.pt`. The final adapter depends on
`v31.pt`. The runner accepts any subset of `--arms direct fixed no_recovery adaptive`.
Keep one writer per arm. The collector skips existing trajectories, and the runner
resumes from the per-arm JSON files. Archive both datasets and results before
changing the protocol or rebuilding upstream weights. See the
[v3.3 evaluation report](benchmarks/JEPA_V33_REPORT.md).

## JEPA v3.4 visual localization and locked LIBERO ablations

Use the local benchmark environment with LIBERO, offline vision and language
encoders, OpenCV, SciPy, MuJoCo, `v31.pt` and `v33.pt`. The controller receives
RGB frames, the nine robot proprioceptive values and a language string.
Each prompt selects an ordered set of learned object slots. The pose estimator
uses the calibrated training view. The CEM servo replans every control tick.
During selected phases the frozen JEPA ensemble scores speed alternatives
from two RGB views with the tactile inputs masked to zero.

To reproduce on a fresh results directory from the repository root, run

```sh
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v34.py
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/augment_v34.py
.venv-bench/bin/python -m jepa_lab.train_v34
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v34.py --mode dev --arms full
.venv-bench/bin/python benchmarks/run_v34.py --mode seal
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v34.py --mode blind
.venv-bench/bin/python benchmarks/summarize_v34.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

The initial run is already sealed. Reuse its manifest for an exact resume or
archive the full results directory before creating a different run. The seal
command uses exclusive creation. The runner accepts subsets of arms, with
one writer per arm. An exact resume needs identical source and weight files.
A rerun on previously disclosed test states counts as a replication. Use a
fresh held-out split to evaluate further model changes. See the
[v3.4 report](benchmarks/JEPA_V34_REPORT.md) for input and metric definitions.

## JEPA v3.5 open-prompt LIBERO evaluation

The [40-task protocol](jepa_lab/protocol_v35.py) reserves two instructions per
suite from fitting the RGB templates. [OpenServo](jepa_lab/v35.py) composes
object slots from the language bank and applies local Grounding DINO detections
and GrabCut foreground masks. Camera calibration is fixed during training.
The two external views feed [rigid tracking](jepa_lab/track_v35.py). The
inherited JEPA velocity gate still uses agent and wrist RGB. The policy receives
language, images and proprioception. The scorer owns task IDs, the simulator,
BDDL goal parsing and geometry. It also runs the fixed ten-step release probe.

Use the benchmark environment with the v3.1 and round-two v3.3 checkpoints,
LIBERO assets and cached vision and language weights, including
`IDEA-Research/grounding-dino-tiny`. This run used PyTorch 2.14.1,
Transformers 5.21.0, SciPy 1.18.1, OpenCV 5.1.0.95, MuJoCo 3.3.7 and
robosuite 1.4.1. The following commands assume a fresh results directory.
Archive previous checkpoints and results together before retraining.

```sh
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v35.py
.venv-bench/bin/python -m jepa_lab.train_v35
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v35.py dev --arms full
.venv-bench/bin/python benchmarks/run_v35.py seal
# Original runner stops at the known OpenCV boundary on libero_10 task 9.
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v35.py blind
# Only at the 312-episode boundary, freeze the prefix and complete the last task.
.venv-bench/bin/python benchmarks/edge_v35.py seal
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/edge_v35.py resume
.venv-bench/bin/python benchmarks/summarize_v35.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

Both seals use exclusive creation. Resume with `blind` before the boundary
amendment, and with `edge_v35.py resume` once the amendment exists. Use at most one writer per suite with `--suites`. Replaying disclosed
starts is a replication. For a new blind study, freeze fresh starts in the
protocol before collecting results. See the [open-prompt report](benchmarks/JEPA_V35_REPORT.md)
and [paired task outcomes](benchmarks/results/v35/tasks.csv).

The [matched placement study](benchmarks/JEPA_V35_PAIRED.md) uses separate
starts and a shared adapter for tasks beyond the original eight. After both
summaries pass validation, run `python -m benchmarks.compare_v35` to rebuild
the [task-level comparison](benchmarks/results/v35/comparison.csv). Only the
adapted v3.4 and PlacementServo rollouts share starts across controllers.

## JEPA v3.6 learned spatial perception and release prediction

The [spatial module](jepa_lab/spatial_v36.py) shares one convolutional heatmap
encoder across calibrated RGB views. The [servo](jepa_lab/v36.py) uses its
class-conditioned estimates, per-episode appearance memory, a pre-open risk
model, and bounded recovery on top of OpenServo. The frozen JEPA speed gate
retains the original front and wrist inputs. Only the evaluator sees simulator
state, goals and success flags. The v3.5 template bank and the camera-edge
fallback are shared across all arms.

Use the v3.5 benchmark environment and local artifacts described above. The
training pipeline expects the original 32 RGB shards in `jepa_lab/data/v35`.
Use a fresh v3.6 data and results directory for a new study and preserve any
existing sealed run. The recorded training run used MPS. Training again may
produce different hashes. The following commands run from the project root.

```sh
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v36.py labels
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v36.py libero_spatial
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v36.py libero_object
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v36.py libero_goal
.venv-bench/bin/python -m jepa_lab.train_v36 heat
.venv-bench/bin/python -m jepa_lab.train_v36
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/dev_v36.py
.venv-bench/bin/python benchmarks/run_v36.py seal
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v36.py blind
.venv-bench/bin/python benchmarks/summarize_v36.py
.venv-bench/bin/python benchmarks/report_v36.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

The exclusive seal covers the controller, evaluation logic, new training JSON
records, checkpoint and inherited core weights. Reuse `blind` for an exact
resume. Parallel jobs must use disjoint `--suites`. Replaying disclosed start
indices is a replication. Choose unused indices for a later blind study.
See the [v3.6 report](benchmarks/JEPA_V36_REPORT.md) and
[task matrix](benchmarks/results/v36/tasks.csv).

## JEPA v3.7 dynamic manipulation and recovery

The [feature extractor](jepa_lab/features_v37.py) consumes the existing RGB
tracker, language, commanded phase and proprioception. A [multi-head
model](jepa_lab/net_v37.py) learns residual translation and rotation, predicts
finger and support contact, estimates bottom clearance relative to the
destination, scores subgoal completion and stability, and proposes a bounded
grasp correction. The [controller](jepa_lab/v37.py) reserves time for later
operations. A [post-loss search](jepa_lab/regrasp_v37.py) uses the v3.6
heatmaps to choose a pickup near the estimated loss position. The simulator
provides supervision only during data collection and metrics during evaluation.

Use the v3.6 benchmark environment, checkpoints and training records. The
protocol uses two training rounds, each split into four disjoint shards. The
second round depends on the first checkpoint. Run the commands below from
the repository root in a fresh experiment directory layout. Preserve existing
artifacts and results before training. Resuming the frozen evaluation only
requires the blind command with the original seal and identical artifacts.

```sh
for round in 1 2
do
    for shard in 0 1 2 3
    do
        MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v37.py "$round" "$shard"
    done
    .venv-bench/bin/python -m jepa_lab.train_v37 "$round"
done
.venv-bench/bin/python benchmarks/diagnose_v37.py
.venv-bench/bin/python benchmarks/run_v37.py seal
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v37.py blind
.venv-bench/bin/python benchmarks/summarize_v37.py
.venv-bench/bin/python benchmarks/report_v37.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

Use one writer per suite with `--suites`. Replaying the disclosed indices is
a replication. Before another blind study, audit remaining starts and change
the split. See the [evaluation report](benchmarks/JEPA_V37_REPORT.md) and
[interactive comparison](benchmarks/results/v37/index.html).

### Matched v3.6 controls for the v3.7 study

The [supplement](benchmarks/paired_v37.py) reuses the 80 SearchServo runs
and the 40 LearnedServo controls at start 40. It runs LearnedServo at 45
and FusionServo at 40 and 45 through the same v3.6 evaluation path. The
strategy constructor changes for FusionServo. The evaluator, seeds, budgets,
release probe and logged input hashes stay fixed. The supplement has its
own manifest and result directory. The original 400 rows remain untouched.

The seal and rollout commands need the frozen local checkpoints and training
records. Use them only for a fresh replication. The last two commands can
rebuild the comparison and Pages files from the published records with the
Python standard library.

```sh
.venv-bench/bin/python -m benchmarks.paired_v37 seal
for shard in 0 1 2 3; do
    MUJOCO_GL=glfw .venv-bench/bin/python -m benchmarks.paired_v37 "$shard"
done
python3 -m benchmarks.summarize_paired_v37
python3 -m benchmarks.report_paired_v37 --pages
```

## JEPA v3.8 physical consistency and hierarchical planning

[Reset generation](benchmarks/data_v38.py) uses independent seeded LIBERO
placement sampling. Training-only teachers label locally generated rollouts.
[Terminal replay](benchmarks/post_v38.py) supplies additional post-release
labels. The [training pipeline](jepa_lab/train_v38.py) fits an action-conditioned
transition model, stage verifier and failure classifier, and extracts
object-relative skill references. [Hierarchy](jepa_lab/v38.py) tracks those
references with proprioceptive feedback. It uses short learned rollouts for
speed selection and for stage transitions. The general controller retains
the v3.7 stack.

Use the existing v3.7 benchmark environment and its exact artifacts.
The results directory contains the sampled initial states and their seal.
Archive the complete directory and associated checkpoints before a new
experiment. For regeneration in a clean workspace, run these commands
from the repository root.

```sh
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v38.py train "$shard"
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v38.py starts "$shard"
done
for shard in 0 1 2
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/post_v38.py "$shard"
done
.venv-bench/bin/python -m jepa_lab.train_v38
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v38.py dev --suites libero_10 libero_goal libero_object
.venv-bench/bin/python benchmarks/run_v38.py seal
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v38.py blind
.venv-bench/bin/python benchmarks/summarize_v38.py
.venv-bench/bin/python benchmarks/report_v38.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

Use the blind command directly for an exact resume. Concurrent processes
must own disjoint suites via `--suites`. A repeated reset stream is a
replication. Select new streams before testing further changes.
See the [v3.8 study](benchmarks/JEPA_V38_REPORT.md) and
[interactive results](benchmarks/results/v38/index.html).

## JEPA v3.9 paired uncertainty study

The simulator uses `Adaptive` in `jepa_lab/v39.py`. Three action-conditioned
models predict local changes in hand position, object position and finger
aperture. The low-level planner compares three gains, while the stage planner
compares advance, dwell and retreat. The paired `no_mpc` arm bypasses both
new searches and keeps the same learned verifier, time allocation, physical
constraints, recovery logic and legacy controller. The `no_hard` arm uses
three separately trained baseline encoders and heads with unchanged rollout
models. It measures the combined effect of the extra trajectories, weighting,
jitter and calibration on stage recognition.

Preserve the v3.8 assets, starts, training traces and terminal observations.
The following commands describe a fresh experiment with an empty v3.9
output directory and data cache. The seal is exclusive. To resume a sealed
experiment, run only the blind command with the original inputs. Disjoint
suites may run concurrently using `--suites`. For another blind experiment,
assign unused streams and exclude the archived layouts before sealing.

```sh
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v39.py "$shard"
done
for shard in 0 1 2
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/mine_v39.py "$shard"
done
.venv-bench/bin/python -m jepa_lab.train_v39
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v39.py dev --suites libero_goal libero_10
.venv-bench/bin/python benchmarks/run_v39.py seal
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v39.py blind
.venv-bench/bin/python benchmarks/summarize_v39.py
.venv-bench/bin/python benchmarks/report_v39.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

The raw suite logs reference the input manifest by SHA-256. Rebuilding the
summary requires local training caches and weights. The offline viewer can
be regenerated from the validated summary and raw logs alone. See the
[v3.9 study](benchmarks/JEPA_V39_REPORT.md) and
[interactive results](benchmarks/results/v39/index.html).

## JEPA v4.0 contact dynamics and residual skill optimization

`ContactServo` extends the v3.9 controller in the simulator. A local network
predicts next-step external normal load, gripper contact, support and eventual
subgoal satisfaction. Only the training collector and evaluator call
`mj_contactForce`. The controller receives RGB, language and proprioception.
It has no access to measured forces, simulator poses, success labels or the
disturbance schedule. Force is a sum of unsigned normal loads across the
robot, so it cannot identify the force vector at a particular fingertip.

Training uses nominal and exploratory rollouts from 22 tasks. The offline
Q network selects one of three translation gains for selected phases.
It uses a target network, double Q targets, a conservative log-sum-exp
penalty and extra weight on unsuccessful trajectories. Forced gripper
commands have zero TD weight and cut the preceding bootstrap. The head
for eventual predicate satisfaction is trained separately from immediate
contact targets within the same network. Verification combines this score
with the inherited completion estimate, task geometry and observed motion.
A failed prerequisite permits one budgeted retry before blocking advancement.

To regenerate in a fresh workspace, retain the v3.9 sealed data, local models,
training caches and prior layouts. Archive the v4.0 model, results and caches
before starting a new experiment. The seal is exclusive. An exact resume
uses the blind command alone. Parallel workers must own disjoint suites.

```sh
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v40.py "$shard"
done
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/mine_v40.py "$shard"
done
.venv-bench/bin/python -B -m jepa_lab.train_v40
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v40.py dev --suites libero_goal libero_10
.venv-bench/bin/python benchmarks/run_v40.py seal
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v40.py blind
.venv-bench/bin/python benchmarks/summarize_v40.py
.venv-bench/bin/python benchmarks/report_v40.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

Each suite contains 240 episodes. Streams 410–415 pair full v4.0 and
v3.9 at every reset. Stream 410 adds twelve ablation and stress conditions.
The report generator uses the local validated summary and checks the
suite digests. A fresh blind study needs new unused streams and layout
exclusions for all preceding experiments.

## JEPA v4.1 adaptive verification and tool-frame dynamics

The three controllers run under one frozen v4.1 driver. ReviewServo uses
the v3.9 hierarchy with v4.0 axis refinement, a new prerequisite rule and
a separately trained dynamics and gain model. The gate combines completion
estimates from the v3.9 and v4.1 encoders. At low scores it checks appearance
in camera views and tests estimated travel or horizontal distance to the
destination. The same tracker is used for visual review and control.

Streams 420–423 provide nominal, exploratory and forced-opening trajectories.
Gripper overrides have zero Q weight and interrupt bootstrapping. Recovery,
early release persistence and terminal rewards shape conservative offline
double Q learning. The gain residual is bounded. The contact target sums
external forces on gripper bodies and moments about the tool origin,
including the moment arm, expressed in the post-step EEF frame.
Simulator contact data is restricted to training and scoring.
Teacher stream 381 adds completion labels. Calibration combines stream 424
and historical training streams 382 and 383. These older trajectories were
seen by inherited components. Stream 425 is for development. The primary
evaluation pairs three controllers across streams 430–435. The extra
conditions use stream 430 alone.

Preserve all parent inputs and the v4.0 manifest. The following commands
describe regeneration with empty v4.1 directories. To resume, run only
the blind command with the original sealed inputs. Workers may own
disjoint suites using the --suites option. Reusing the same layouts after
tuning would be a replication rather than a fresh blind evaluation.

```sh
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v41.py "$shard"
done
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/mine_v41.py "$shard"
done
.venv-bench/bin/python -Bm jepa_lab.train_v41
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v41.py dev --suites libero_goal libero_10
.venv-bench/bin/python benchmarks/run_v41.py seal
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v41.py blind
.venv-bench/bin/python benchmarks/summarize_v41.py
.venv-bench/bin/python benchmarks/diagnose_v41.py
.venv-bench/bin/python benchmarks/report_v41.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

## JEPA v4.2 physical verification and contact skills

PhysicalServo combines the inherited hierarchy with estimated cavity
clearances, a projected RGB burner indicator and three independently
resampled contact and Q networks. It uses geometric priors for appliances.
The controller never receives simulator predicates or measured contacts.
The audit uses MuJoCo contact forces and contact-point body Jacobians.
Slip labels use tangential relative speed above 0.03 m/s. A drop requires
an elevated target with bilateral contact over two steps, followed by
two steps with neither finger loaded and at least 25 mm change in the
hand-to-target vector during lift, transport or retry. Reacquisition
requires a second elevated bilateral grasp of that same target.

Regeneration requires all frozen v4.1 inputs and clean v4.2 caches and
outputs. The data generator excludes the archived v3.8 through v4.1 layouts.
Streams 440–443 train the ensemble, 444 validates predictions and 445 is
for development. The eight blind streams 450–457 pair four controllers.
The first two add ablations and disturbances. The blind runner resumes
from complete episodes. Only use parallel workers on disjoint suites.
Use new streams and extend the archived layout exclusions for any new
blind experiment.

```sh
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/data_v42.py "$shard"
done
for shard in 0 1 2 3
do
    MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/mine_v42.py "$shard"
done
.venv-bench/bin/python -Bm jepa_lab.train_v42
MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v42.py dev --suites libero_goal libero_10
.venv-bench/bin/python benchmarks/run_v42.py seal
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw .venv-bench/bin/python benchmarks/run_v42.py blind
.venv-bench/bin/python benchmarks/summarize_v42.py
.venv-bench/bin/python benchmarks/diagnose_v42.py
.venv-bench/bin/python benchmarks/report_v42.py
.venv-bench/bin/python -B -m unittest discover -s tests -p 'test_*.py'
```

## JEPA v4.3 intervention value and recovery timing

The v4.1 servo retains its nominal trajectory, wrench and release guard.
The v4.2 verifier checks physical evidence at prerequisite transitions.
During transport the v4.3 observer distinguishes slip warnings from
consecutive loss evidence. A separate contextual bandit estimates the
return difference between restarting and continuing. Admission requires
a budget check and a positive margin after uncertainty discounting.
The observer uses proprioception and tracked state. Target-specific MuJoCo
contact speeds, drop times and predicates are training or audit labels.

Generate in a clean v4.3 experiment directory with the frozen previous
inputs. Training uses 460–462, validation uses 463, development uses 464.
Repair replays mismatched prefixes in fresh environments. The trainer
excludes remaining mismatches. A seal binds the accepted starts, code,
training samples, model and parent experiment. Resume only the blind
command against an existing seal, with one writer per suite. The 320
layouts in streams 470–477 are now reserved for reproduction. Use new
streams and exclude these layouts for future blind studies.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw
for shard in 0 1 2 3
do
    .venv-bench/bin/python -B benchmarks/data_v43.py "$shard"
    .venv-bench/bin/python -B benchmarks/mine_v43.py "$shard"
    .venv-bench/bin/python -B benchmarks/mine_v43.py "$shard" --repair
done
.venv-bench/bin/python -Bm jepa_lab.train_v43
.venv-bench/bin/python -B benchmarks/run_v43.py dev --suites libero_goal libero_10
.venv-bench/bin/python -B benchmarks/run_v43.py seal
.venv-bench/bin/python -B benchmarks/run_v43.py blind
.venv-bench/bin/python -B benchmarks/summarize_v43.py
.venv-bench/bin/python -B benchmarks/diagnose_v43.py
.venv-bench/bin/python -B benchmarks/report_v43.py
```

## JEPA v4.4 grasp lifecycle

The lifecycle observer accumulates a grasp reference during lift and
transport. Empty lift retries follow v4.1. Sustained aperture or
tracking drift can slow transport before confirmation. Once loss is
confirmed the recovery selector uses the first actionable alarm, local
advantage and uncertainty. The training runner compares continuing
and restarting at matching simulation states and verifies pre-action
features, finger readings and disturbance onset. Extra disturbances
reuse training layouts only. Low coverage defaults to allowing recovery
after confirmation and the budget check. Release selection conditions
the v4.3 skill on the instruction, destination type and learned score.
Microwave control uses estimated cavity margins and predicted local
contact load. The v4.2 physical prerequisite check remains active.

The runner records an independent attempt-level contact audit in
history44. It discards the reference outside lift and transport or on
a commanded opening, retaining externally forced openings. states44 and
events44 contain observer transitions and benefit decisions. See
[the experiment report](benchmarks/JEPA_V44_REPORT.md).

Use clean v4.4 caches and the frozen parent artifacts for reproduction.
Streams 480–484 train the selector, 485 validates it, 486 supports
development and 490–497 are reserved for reproducing the blind test.
Only resume against the same seal. Use disjoint suite writers.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw
for shard in 0 1 2 3
do
    .venv-bench/bin/python -B benchmarks/data_v44.py "$shard"
    .venv-bench/bin/python -B benchmarks/mine_v44.py "$shard"
    .venv-bench/bin/python -B benchmarks/mine_v44.py "$shard" --extra
done
.venv-bench/bin/python -Bm jepa_lab.train_v44
.venv-bench/bin/python -B benchmarks/run_v44.py dev --suites libero_goal libero_10 libero_object
.venv-bench/bin/python -B benchmarks/run_v44.py seal
.venv-bench/bin/python -B benchmarks/run_v44.py blind
.venv-bench/bin/python -B benchmarks/summarize_v44.py
.venv-bench/bin/python -B benchmarks/diagnose_v44.py
.venv-bench/bin/python -B benchmarks/report_v44.py
```

## JEPA v4.5 calibrated evidence and precision placement

The six primary policies share all eight layouts per task. The combo
policy is the frozen v4.4 physical_skills arm with v4.1 recovery.
The new observer uses tracked hand-to-object displacement, aperture
history, inferred grip and support, and previous action-conditioned
finger load and slip predictions. Measured MuJoCo contacts are used for
labels and independent audit only. Logistic contact estimation and a
ridge model of paired recovery returns are fitted on streams 500–505.
Training includes 160 extra unforced starts on eight tasks (520–539).
Stream 506 calibrates probabilities and the return intercept, 507
validates them, and 508 is used for placement development. The recovery
selector checks bilateral contact probability before comparing the
return estimate to a threshold dependent on opening. The no_fusion
arm removes the contact veto only. The value estimator still uses
multimodal features.

The microwave controller checks local straight-line sweeps of an inflated
mug envelope against cavity boxes and several door orientations using
the task yaw prior and estimated handle position. A blocked sweep set
triggers recentering. These checks are local approximations and do not
certify a collision-free arm trajectory. See the
[experiment report](benchmarks/JEPA_V45_REPORT.md).

Use clean v4.5 caches for regeneration and retain all parent inputs.
Never overwrite an existing seal. Resume only the blind command with
one writer per suite. Streams 510–517 are reserved for reproduction.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw
for shard in 0 1 2 3
do
    .venv-bench/bin/python -B benchmarks/data_v45.py "$shard"
done
for shard in 0 1 2 3
do
    .venv-bench/bin/python -B benchmarks/mine_v45.py "$shard"
    .venv-bench/bin/python -B benchmarks/mine_v45.py "$shard" --natural
done
.venv-bench/bin/python -Bm jepa_lab.train_v45
.venv-bench/bin/python -B benchmarks/run_v45.py dev --suites libero_goal libero_10 libero_object
.venv-bench/bin/python -B benchmarks/run_v45.py seal
.venv-bench/bin/python -B benchmarks/run_v45.py blind
.venv-bench/bin/python -B benchmarks/summarize_v45.py
.venv-bench/bin/python -B benchmarks/diagnose_v45.py
.venv-bench/bin/python -B benchmarks/report_v45.py
.venv-bench/bin/python -B benchmarks/analysis_v45.py
```
