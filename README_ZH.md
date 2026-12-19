<div align="center">

# 🦾 Kinesis

### Real-Time Full-Duplex World-Model Robot-Using Agent (RUA)

**面向连续物理时空与多具身真机协同的实时全双工世界模型机器人智能体**

🌐 [**English**](./README.md) ([`README_EN.md`](./README_EN.md)) &nbsp;|&nbsp; **简体中文**

[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA_%7C_CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./rua/real_models.py)
[![MuJoCo Benchmarks](https://img.shields.io/badge/Official_MuJoCo-99%2F99_(100%25)-10B981?style=flat-square)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
[![LIBERO](https://img.shields.io/badge/LIBERO_40-40%2F40_(100%25)-059669?style=flat-square)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
[![JEPA v2](https://img.shields.io/badge/Kinesis--JEPA_v2-246_Hz_(4.06ms)-8B5CF6?style=flat-square)](./benchmarks/JEPA_ABLATION_REPORT.md)
[![Multi-Embodiment](https://img.shields.io/badge/Multi--Embodiment-Arm_%2B_DexHand_%2B_Microduck_%2B_Unitree_Go2-F59E0B?style=flat-square)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)
[![Terrains](https://img.shields.io/badge/Simulated_Terrains-6_Real--World_Environments-0EA5E9?style=flat-square)](./rua/terrains.py)

[核心亮点](#-核心亮点) · [视觉预览](#-视觉预览) · [系统架构](#-系统架构) · [定量评测](#-定量评测与消融结果) · [快速开始](#-快速开始) · [多具身与真机](#-多具身硬件总线与-sim2real-真机) · [JEPA v2 实验台](#-kinesis-jepa-v2-对比评测与训练) · [API 参考](#-rest--websocket-接口速查)

</div>

---

**Kinesis** 是一套开箱即用、面向连续物理时空与真实硬件部署的 **实时全双工具身机器人智能体（Robot-Using Agent, RUA）** 系统。它在单一轻量运行时内无缝融合：

- **Omni 全双工流式语音交互**（含 16.8 MB 4-bit **Earlybird-29M** 80 ms 预测式流式 ASR + **Faster-Whisper**）
- **自研训练的 Kinesis-JEPA v2 视觉-动作世界模型**（EMA + VICReg 抗坍塌 + Roll-JEPA $4\times 4$ 时间分解 BPTT + OpenSolved ZT-CTA 反义动词切空间）
- **双速具身智能体与 3D 时空记忆**（`< 50 ms` System 1 反射 + System 2 技能规划 + 3D 物体移动账本）
- **四通道多具身真机硬件总线 × 6 大多地形模拟环境**（7-DOF 机械臂 × 5 指灵巧手 × 15-DOF **Pollen/NVIDIA Microduck** × 12-DOF **宇树 Unitree Go2 / B2 机器狗**，支持光学实验台 / 户外台阶与 15° 斜坡 / 野外崎岖碎石 / 工业物流仓储 / 居家实木厨房 / 城市草坪公园 6 大解析同步真实地形一键切换）
- **在线可视化 3D PBR 工作室 & 99 项官方 MuJoCo 具身基准实时验证台**

---

## ✨ 视觉预览

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/studio_overview.png" alt="Kinesis 3D PBR Studio Overview" />
      <br />
      <sub><b>HDRI PBR 3D 具身交互台</b>：7-DOF Franka Panda + 5 指灵巧手 + 15-DOF NVIDIA Microduck 小黄鸭 + ZED 2i 双视角光学台</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/assets/dexhand_microduck_closeup.png" alt="Dexterous Hand and NVIDIA Microduck Closeup" />
      <br />
      <sub><b>零穿模 5 指灵巧手 × NVIDIA Microduck 同台协同</b>：9 种语义手势实时力控反馈 + 小黄鸭双足步态/凝视/表情联动</sub>
    </td>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/unitree_go2_hero.png" alt="宇树 Unitree Go2 官方 12-DOF CAD 与 Microduck" />
      <br />
      <sub><b>宇树 Unitree Go2 官方 12-DOF CAD（196k 三角面，BSD-3-Clause）× Microduck</b>：<code>Unitree / 02</code> 浮雕机身、4D 激光雷达 L1 圆顶、3-DOF 解析腿部逆解、招手打招呼与 SDK2 DDS-UDP HIL 网桥</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/assets/microduck_4colorways.png" alt="官方 Microduck 四套官方配色 CAD" />
      <br />
      <sub><b>Pollen / NVIDIA Microduck 官方 15-DOF CAD（107k 三角面，Apache-2.0）</b>：居中单颗 M12 镜头眼 + 物理铰链抓物嘴 + 4 套官方配色（<b>Cream / Graphite / Lavender / Sky</b>）一键切换</sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="./docs/assets/terrains_6worlds.png" alt="6 大真实具身多地形模拟环境" width="98%" />
      <br />
      <sub><b>6 大真实多地形具身模拟环境</b>：精密光学实验台 · 户外 4 级台阶与 15° 斜坡 · 野外崎岖碎石沙地 · 工业物流仓储车间 · 居家实木厨房客厅 · 城市草坪公园</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="./docs/assets/benchmark_workbench.png" alt="Kinesis Online Benchmark Verification Workbench" width="98%" />
  <br />
  <sub><b>Online Benchmark Verification Workbench (<code>/#benchmarks</code>)</b>：在线实时评测、3D 轨迹检视与回放全部 99 项官方 MuJoCo 基准任务及 JEPA v2 四模型消融指标</sub>
</p>

<p align="center">
  <img src="./docs/assets/mujoco_dualview_collage.png" alt="MuJoCo Dual-View Sim2Real Collage" width="98%" />
  <br />
  <sub><b>官方 MuJoCo 双视角（Exo + Wrist）闭环实景</b>：robosuite Franka Panda &amp; Official LIBERO 全 4 套件</sub>
</p>

---

## 🌟 核心亮点

| 能力维度 | 关键特性与实测指标 | 核心模块 |
| :--- | :--- | :--- |
| **🎙️ Omni 全双工与预测式 ASR** | 集成 **`sahilmahendrakar/Earlybird-29M`**（16.8 MB 4-bit，80 ms 步长，句中 `0.40 s` 预触发 `HARD_STOP`）与 **`Systran/faster-whisper-tiny`**；`< 20 ms` 半句急停（P50 `0.024 ms`）、搬运易碎品零跌落、任务不停机并发只读问答、Barge-In 实时打断重规划 | [`rua/omni_duplex.py`](./rua/omni_duplex.py)<br/>[`rua/earlybird_asr.py`](./rua/earlybird_asr.py) |
| **🧠 Kinesis-JEPA v2 世界模型** | 结合 **EMA Target + Full-Rank VICReg**、**Roll-JEPA $4\times 4$ BPTT** 与 **ZT-CTA 中心化切空间**；`5.93M` 参数、Apple M3 Max MPS 推理仅 **`4.06 ms` (`246.3 Hz`)**，16 步滚动余弦 **`0.9751`**、有效秩 **`19.87`**（无 EMA Roll-JEPA 的 **4.44×**）、未见反义动词辨别 **`50.0%`**、纯视觉无特权坐标闭环 LIBERO SR 为 Roll-JEPA 的 **2×** | [`jepa_lab/models.py`](./jepa_lab/models.py)<br/>[`rua/jepa.py`](./rua/jepa.py)<br/>[`rua/real_models.py`](./rua/real_models.py) |
| **⚡ 本地五大基础模型中心** | 零云端 API Key 即可全本地自动热加载 **5/5 模型**：`DINOv2-small`（MPS `43.5 FPS`）+ `Kinesis-JEPA v2`（MPS `246 Hz`）+ `Grounding-DINO-tiny`（172M 开放词检测）+ `Earlybird-29M`（29M 4-bit）+ `Faster-Whisper-tiny`（39M int8），并支持 `/v1/config` 热切外部 OpenAI 兼容 VLM/LLM | [`rua/real_models.py`](./rua/real_models.py)<br/>[`rua/llm_bridge.py`](./rua/llm_bridge.py) |
| **🤖 三通道多具身硬件总线** | 向后兼容的增量三通道 DAL，支持同时在线、并发指令控与三端同步硬件急停：<br/>• **Ch-1 机械臂**：Franka Panda/FR3 UDP (`:9100`) · LeRobot SO-100 串口 · UR3e/5e TCP<br/>• **Ch-2 灵巧手**：Inspire RH56 Modbus-RTU · LEAP 16-DOF Dynamixel 2.0 · Unitree Dex3 (`:9205`)<br/>• **Ch-3 桌面机器人**：**NVIDIA Microduck / Open Duck Mini (15-DOF)** UDP & Feetech STS3215 (`:9200`) · Reachy Mini | [`rua/real_robots.py`](./rua/real_robots.py)<br/>[`rua/dexterous_hand.py`](./rua/dexterous_hand.py)<br/>[`rua/desktop_robots.py`](./rua/desktop_robots.py) |
| **📷 Sim2Real 双视角与 3D PBR** | WebGL2 实拍 HDRI（`lab_studio.hdr` / `warm_room.hdr`）+ 134,888 三角面真实 Franka CAD 网格 + 同步 `Exo ZED 2i / Wrist RealSense D435i` 双视角，并支持一键切入浏览器 WebRTC / OpenCV USB·RTSP / RealSense D435i 真实物理摄像头 | [`web/renderer3d.js`](./web/renderer3d.js)<br/>[`rua/real_cameras.py`](./rua/real_cameras.py) |
| **📊 99 项官方 MuJoCo 在线评测** | 接入 **Gymnasium-Robotics**（Fetch + FrankaKitchen）、**Meta-World MT50**、**robosuite v1.4.1** 与 **Official LIBERO 40** 全量 99 项官方任务，零样本达成 **99/99 任务全通（239/247 回合 = `96.8%`）**，支持在 `/#benchmarks` 实时运行、逐帧回放与 3D 轨迹检视 | [`benchmarks/official/`](./benchmarks/official/)<br/>[`web/benchmark_lab.js`](./web/benchmark_lab.js) |

---

## 🏗️ 系统架构

```mermaid
flowchart TB
    subgraph L1["Layer 1 · Omni 全双工交互层"]
        ASR["Earlybird-29M (80ms 流式 EN) · Faster-Whisper (ZH/EN) · Text"]
        Arb["Full-Duplex Arbiter: HARD_STOP (<20ms) | BARGE_IN | READ_ONLY_QA | MULTI-EMBODIMENT"]
        ASR --> Arb
    end

    subgraph L2["Layer 2 · 双速具身智能体与 3D 时空记忆"]
        S1["System 1 Fast Loop (<50ms)<br/>半句急停 · 防滑保持 · 微调 · 并发问答"]
        S2["System 2 Slow Loop (Async)<br/>HTN/VLM 多步规划 · Grounding-DINO · 惊奇度反思"]
        Mem["Embodied Spatial Memory<br/>3D 物体移动账本 · 时空关键帧 · 事件回溯"]
        S1 <--> Mem
        S2 <--> Mem
    end

    subgraph L3["Layer 3 · 世界模型与本地 5/5 基础模型中心"]
        Hub["On-Device Model Hub (Apple MPS / CUDA / CPU)<br/>DINOv2-small · Kinesis-JEPA v2 (4.06ms) · Grounding-DINO · Earlybird-29M · Faster-Whisper"]
        MPC["SE(3) CEM MPC (K=64, H=8) + ZT-CTA 切空间 z_goal = z_t + m_hat<br/>实时视觉惊奇度 ℰ_t 检测 + 动态障碍绕行"]
        Hub --> MPC
    end

    subgraph L4["Layer 4 · 三通道多具身 DAL 与 Sim2Real 硬件层"]
        Ch1["Ch-1 机械臂<br/>Franka 7-DOF · SO-100 · UR5e"]
        Ch2["Ch-2 灵巧手<br/>Inspire RH56 · LEAP 16-DOF · Dex3"]
        Ch3["Ch-3 桌面机器人<br/>NVIDIA Microduck 15-DOF · Reachy Mini"]
        Cam["双视角视觉<br/>HDRI WebGL2 · WebRTC · OpenCV · RealSense D435i"]
    end

    L1 --> L2 --> L3 --> L4
```

详细形式化定义与 Sim2Real 演进路径请参阅 [`ARCHITECTURE.md`](./ARCHITECTURE.md)。

---

## 📊 定量评测与消融结果

### 1. 全量 99 项官方 MuJoCo 具身基准（纯零样本 Zero-Shot · v4）

严格采用各官方仿真器原生 `check_success()` / `info["success"]` 判定，完整明细见 [`benchmarks/OFFICIAL_BENCHMARK_REPORT.md`](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)：

| 官方基准套件 | 规模 | v1 基线 | v4 最终结果 | 相对提升 | 关键指标 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Gymnasium-Robotics · Fetch** | 4 任务 × 10 = 40 回合 | 87.5% | **92.5%** (`37/40`) | +5.0% | `FetchSlide-v4` 误差降 **3.9×** |
| **Gymnasium-Robotics · `FrankaKitchen-v1`** | 4 子任务 × 5 = 5 回合 | `1.0 / 4` | **`4.0 / 4.0` (100%)** | +3.0 子任务 | 7-DOF `mj_jacSite` DLS IK |
| **Meta-World · MT50**（含 MT10） | 50 任务 × 3 = 150 回合 | 57.3% | **97.3%** (`50/50` 过) | +40.0% | **MT10 `100.0%` (`30/30`)** · 全套 `9.3 s` |
| **robosuite v1.4.1 (Franka Panda)** | 4 任务 × 3 = 12 回合 | 41.7% | **91.7%** (`4/4` 过) | +50.0% | `Lift/Stack/Door` 100% · MPS DINOv2 `19–23 ms` |
| **Official LIBERO（全 4 套件）** | 40 BDDL 任务 | 27.5% | **100.0%** (`40/40`) | +72.5% | `Spatial / Object / Goal / 10` 全 10/10 |
| **全量汇总** | **99 任务 · 247 回合** | `55 / 99` | **`99 / 99` (100% 覆盖)** | **+44 任务** | **239 / 247 回合 (`96.8%`) · 93 项满分** |

### 2. Kinesis-JEPA v2 四模型受控消融评测（Apple M3 Max MPS & 纯视觉无特权坐标闭环）

在 **4,706 帧真实 MuJoCo LIBERO 双视角数据 + 双向动词位移集** 上同数据对比，**全程禁用 3D 物体真值坐标**（完整报告见 [`benchmarks/JEPA_ABLATION_REPORT.md`](./benchmarks/JEPA_ABLATION_REPORT.md)）：

| 模型对比 | 参数量 | 16 步余弦 `cos(t+16)` ↑ | 16 步相对 L2 ↓ | 有效秩 `EffRank` ↑ | Surprise ROC-AUC ↑ | 未见反义动词零样本 ↑ | 纯视觉闭环 LIBERO SR ↑ | MPS 推理耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0 · Kinesis Online Linear（原基线）** | `0.36M` | `0.5625` | `1.5841` | `24.60` *(固定QR)* | `0.7517` *(slip 0.51)* | `0.0%` | `0/8 (0.0%)` | `1.29 ms` |
| **M1 · Roll-JEPA** (`h=4×4` BPTT · 无EMA) | `2.84M` | `0.9561` | `0.2698` | `4.48` ⚠️*(低秩压缩)* | **`0.9756`** | `0.0%` | `1/8 (12.5%)` | `3.00 ms` |
| **M2 · OpenSolved-JEPA** (ZT-CTA 切空间) | `4.53M` | `0.8837` | `0.4561` | `7.01` | `0.9601` | `16.7%` | `0/8 (0.0%)` | `7.61 ms` |
| **M3 · Kinesis-JEPA v2（融合生产版）** | **`5.93M`** | **`0.9751` ★** | **`0.1692` ★** | **`19.87` ★ (4.4× M1)** | `0.9224` *(tp 1.00)* | **`50.0%` ★** | **`2/8 (25.0%)` ★ (2× M1)** | **`4.06 ms` (`246 Hz`)** |

### 3. 内置 5 组全链路系统基准

完整数据见 [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md)：
- **LIBERO 风格操控**：`10/10 (100%)`，平均落点误差 `11.0 mm`，实时倍率 `6.9×`
- **JEPA 动态避障消融**：完整 MPC `100%`（最小净空 `+36.1 mm`）vs. 去避障对照组 `80%`（穿入障碍 `-11.7 mm`，告警增 `2.8×`）
- **JEPA 异常检测与恢复**：`TPR 100% / FPR 0%`，信噪比 `11.24×`，扰动重抓取恢复 `4/4 (100%)`
- **Omni 全双工 & 记忆**：半句急停 P50 `0.024 ms`、易碎品跌落 `0.0%`、并发 QA 零中断 `100%`、记忆回溯 `100%`
- **Franka 7-DOF IK & UDP HIL**：50 点 IK P95 误差 `1.52 mm`（`2.46 ms`）；200 包 UDP HIL 丢包 `0%`、P50 RTT `0.097 ms`

---

## ⚡ 快速开始

### 1. 克隆并安装依赖

```bash
git clone https://github.com/isLinXu/Kinesis.git
cd Kinesis

# 推荐使用 Python 3.10–3.12 虚拟环境
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 一键启动 Kinesis Studio

```bash
./run.sh
# 或指定端口与 Python 环境
KINESIS_PYTHON=python3 ./run.sh --host 127.0.0.1 --port 8790
```

启动后浏览器会自动打开：
- **🦾 3D 具身交互台**：`http://127.0.0.1:8790`（体验双视角 PBR、语音全双工打断、灵巧手、NVIDIA Microduck 小黄鸭与真机热接入）
- **📊 Benchmark 在线评测台**：`http://127.0.0.1:8790/#benchmarks`（查看/实时运行 99 项官方 MuJoCo 基准与 **JEPA v2 四模型消融对比 & ZT-CTA 切空间探针**）

> **提示**：首次加载 Hugging Face 开源模型（`facebook/dinov2-small`、`IDEA-Research/grounding-dino-tiny`、`sahilmahendrakar/Earlybird-29M`、`Systran/faster-whisper-tiny`）会自动缓存到本地；训练好的生产权重 `jepa_lab/checkpoints/kinesis_jepa_v2.pt` 已随仓库提供，启动后即自动热加载到 MPS/CUDA/CPU。

### 3. 运行全链路验证与基准测试

```bash
# 全链路端到端验证（涵盖 JEPA MPC、Omni 全双工、HTTP/WS、HIL、5 大模型与三通道多具身）
python3 tests/verify_rua.py

# 内置 5 组定量基准与消融评测
python3 benchmarks/run_benchmarks.py

# （可选）全量 99 项官方 MuJoCo 具身基准（需在独立环境中安装 mujoco / gymnasium-robotics / metaworld / robosuite / LIBERO）
python3 benchmarks/official/run_full_official_benchmarks.py --suites all
```

---

## 🦾 多具身硬件总线与 Sim2Real 真机

Kinesis 提供 **3 套独立可本地实测的硬件在环（HIL）UDP 协议网桥**，与真实物理串口/TCP/RS485 驱动共享同一套安全护栏与全局同步急停（详见 [`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)）：

```bash
# 终端 1：Franka Emika Panda / FR3 7-DOF 机械臂 HIL 网桥 (udp://127.0.0.1:9100)
python3 tools/hil_robot_bridge.py --host 127.0.0.1 --port 9100

# 终端 2：NVIDIA Microduck / Open Duck Mini 15-DOF 桌面机器人 HIL 网桥 (udp://127.0.0.1:9200)
python3 tools/hil_microduck_bridge.py --host 127.0.0.1 --port 9200

# 终端 3：5 指仿生灵巧手（Inspire RH56 / LEAP 16-DOF / Unitree Dex3）HIL 网桥 (udp://127.0.0.1:9205)
python3 tools/hil_dexhand_bridge.py --host 127.0.0.1 --port 9205

# 终端 4：宇树 Unitree Go2 / B2 12-DOF 机器狗 SDK2/DDS HIL 网桥 (udp://127.0.0.1:9215)
python3 tools/hil_unitree_bridge.py --host 127.0.0.1 --port 9215
```

在 Studio 右侧 **「真实模型 & 硬件」** 面板即可一键连接上述三端网桥或切换至实体串口/TCP 驱动（LeRobot SO-100、UR5e、Inspire RS485、LEAP Dynamixel 2.0、Open Duck Mini Feetech STS3215），以及本机/USB/iPhone WebRTC、OpenCV RTSP 或 Intel RealSense D435i 真实摄像头。

---

## 🧪 Kinesis-JEPA v2 对比评测与训练

如需复现 `M0 / M1 (Roll-JEPA) / M2 (OpenSolved ZT-CTA) / M3 (Kinesis-JEPA v2)` 全套对比训练与纯视觉无特权坐标闭环评测：

```bash
# 1. 采集真实双视角 MuJoCo LIBERO + 双向动词位移数据集
python3 jepa_lab/dataset.py

# 2. 在 MPS/CUDA 上训练全部 4 模型并执行四维消融 + 纯视觉闭环 LIBERO 评测
python3 jepa_lab/train_and_eval.py

# 仅重训并更新生产模型 Kinesis-JEPA v2
python3 jepa_lab/train_and_eval.py --only-m3
```

---

## 📡 REST & WebSocket 接口速查

| 端点 | 方法 | 说明 |
| :--- | :---: | :--- |
| `/ws` | `WS` | 25 Hz 实时状态流、流式 `Earlybird-29M` PCM 音频分片、语音打断与三端设备控制 |
| `/v1/state` · `/v1/skills` | `GET` | 当前完整多具身/JEPA/记忆状态快照与 12 项具身技能注册表 |
| `/v1/config` | `GET/POST` | 热切换本地规划器与外部 OpenAI 兼容 VLM/LLM、调整 JEPA MPC 超参数 |
| `/v1/models` · `/v1/models/load` | `GET/POST` | 查看与按需热加载本地 5/5 基础模型 |
| `/v1/vision/frame` · `/v1/vision/detect` | `POST` | DINOv2 + Kinesis-JEPA v2 双视角实时编码/惊奇度与 Grounding-DINO 开放词检测 |
| `/v1/jepa/benchmark` · `/v1/jepa/predict` | `GET/POST` | 获取四模型消融结果 & 在线触发 ZT-CTA 切空间反义动词探针与 16 步 rollout |
| `/v1/asr` | `POST` | 统一本地端侧 ASR（自动路由 `Earlybird-29M` EN / `Faster-Whisper` ZH·EN） |
| `/v1/hardware` · `/v1/hardware/{robot,dexhand,desktop_robot,camera}` | `GET/POST` | 扫描并热接入三通道多具身硬件与真实摄像头 |
| `/v1/dexhand/{state,command}` · `/v1/desktop_robot/{state,command}` | `GET/POST` | 独立读取与并发控制灵巧手与 NVIDIA Microduck 桌面机器人 |
| `/v1/benchmarks/{catalog,run,run_batch,stop,trajectory}` | `GET/POST` | 驱动在线可视化 MuJoCo 基准评测与 3D 轨迹回放 |

---

## 📁 项目结构

```text
Kinesis/
├── server.py                       # 异步 HTTP + RFC 6455 WebSocket 服务入口
├── run.sh                          # 跨环境一键启动脚本
├── config.toml                     # 运行时、JEPA MPC 与模型桥接配置
├── requirements.txt                # 核心与本地模型依赖清单
├── rua/                            # 核心 RUA 引擎（四层架构）
│   ├── omni_duplex.py              # Layer 1 · 全双工流式仲裁、半句急停与并发问答
│   ├── earlybird_asr.py            # Layer 1 · Earlybird-29M 4-bit 80ms 预测式流式 ASR
│   ├── agent.py & memory.py        # Layer 2 · 双速具身规划器与 3D 时空记忆账本
│   ├── llm_bridge.py               # Layer 2 · 零依赖 OpenAI 兼容端点热切桥接
│   ├── jepa.py & real_models.py    # Layer 3 · JEPA CEM MPC 与 5/5 本地基础模型中心
│   ├── embodiment.py & franka_kinematics.py  # Layer 4 · 7-DOF Franka 解析 IK 与物理引擎
│   ├── real_robots.py & real_cameras.py      # Layer 4 · 机械臂与真机双视角摄像头驱动
│   ├── dexterous_hand.py           # Layer 4 · Inspire RH56 / LEAP / Dex3 灵巧手驱动
│   ├── desktop_robots.py           # Layer 4 · NVIDIA Microduck / Reachy Mini 桌面机器人驱动
│   └── runtime.py & ws_server.py & benchmark_manager.py
├── jepa_lab/                       # Kinesis-JEPA v2 对比评测与专项训练实验台
│   ├── dataset.py                  # 双视角 MuJoCo LIBERO + 双向动词位移数据采集
│   ├── models.py                   # M0 线性 / M1 Roll-JEPA / M2 ZT-CTA / M3 Kinesis-JEPA v2
│   ├── train_and_eval.py           # 四模型 MPS 受控消融训练与纯视觉闭环 LIBERO 评测
│   └── checkpoints/kinesis_jepa_v2.pt  # 已训练生产级权重 (5.93M, MPS 4.06ms)
├── web/                            # HDRI PBR 3D Sim2Real Studio & 在线评测台前端
│   ├── index.html & style.css & app.js
│   ├── renderer3d.js               # Three.js WebGL2 PBR（Franka + 灵巧手 + Microduck）
│   ├── benchmark_lab.js            # 99 项官方基准轨迹回放与 JEPA v2 消融探针面板
│   ├── assets/                     # Franka 3D CAD 网格与实拍 HDRI 环境贴图
│   └── vendor/                     # 离线 Three.js 模块
├── tools/                          # 独立三通道 HIL UDP 协议网桥（Arm / Microduck / DexHand）
├── benchmarks/                     # 内置 5 组基准 + 99 项官方 MuJoCo 基准套件与报告
├── tests/verify_rua.py             # 全链路自动化回归测试套件
└── docs/                           # 多具身设备规格与视觉展示资源
```

---

## 📚 延伸文档

- [系统架构设计 (`ARCHITECTURE.md`)](./ARCHITECTURE.md)
- [多具身设备接入规格：灵巧手 × NVIDIA Microduck (`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)
- [全量 99 项官方 MuJoCo 基准评测报告 (`benchmarks/OFFICIAL_BENCHMARK_REPORT.md`)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
- [Kinesis-JEPA v2 四模型对比评测与训练报告 (`benchmarks/JEPA_ABLATION_REPORT.md`)](./benchmarks/JEPA_ABLATION_REPORT.md)
- [系统五维定量基准与消融报告 (`benchmarks/BENCHMARK_REPORT.md`)](./benchmarks/BENCHMARK_REPORT.md)

---

## 📄 开源协议

本项目基于 [Apache License 2.0](./LICENSE) 开源发布。
