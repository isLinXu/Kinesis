# Kinesis: 面向具身智能的实时全双工世界模型机器人智能体架构设计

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
