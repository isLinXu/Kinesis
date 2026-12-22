<div align="center">

# 🦾 Kinesis

### 语音交互、机器人控制与仿真评测工作台

让机械臂去拿红杯，途中改口让它拿绿瓶。在同一个浏览器窗口里，观察夹爪、腕部相机和任务日志如何响应这次打断。

🌐 [**English**](./README.md) ([`README_EN.md`](./README_EN.md)) &nbsp;|&nbsp; **简体中文** &nbsp;|&nbsp; 🌍 [**项目主页 (GitHub Pages)**](https://islinxu.github.io/Kinesis/?lang=zh) &nbsp;|&nbsp; 🤗 [**Hugging Face 模型库 (8)**](https://huggingface.co/gatilin) &nbsp;|&nbsp; 🎬 [**1080p 演示视频**](./docs/assets/kinesis_demo.mp4)

[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-0EA5E9?style=flat-square&logo=githubpages&logoColor=white)](https://islinxu.github.io/Kinesis/?lang=zh)
[![Hugging Face Models](https://img.shields.io/badge/Hugging_Face-8_JEPA_Models-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/gatilin)
[![License](https://img.shields.io/badge/License-Apache_2.0-2563EB?style=flat-square)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](./requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-MPS_%7C_CUDA_%7C_CPU-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](./rua/real_models.py)
[![MuJoCo Benchmarks](https://img.shields.io/badge/MuJoCo-99_tasks-10B981?style=flat-square)](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
[![JEPA v2](https://img.shields.io/badge/Kinesis--JEPA_v2-246_Hz_%C2%B7_0.9976_AUC-8B5CF6?style=flat-square)](https://huggingface.co/gatilin/Kinesis-JEPA-v2)
[![Stress Safety](https://img.shields.io/badge/Chaos_Safety_Violations-0.0%25_(0%2F100)-059669?style=flat-square)](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)
[![Voice Duplex](https://img.shields.io/badge/Voice_Duplex_I%2FO-25%2F26_(96.2%25)-14B8A6?style=flat-square)](./benchmarks/VOICE_DUPLEX_REPORT.md)
[![Multi-Embodiment](https://img.shields.io/badge/4_Channels-Arm_%2B_DexHand_%2B_Microduck_%2B_Unitree_Go2-F59E0B?style=flat-square)](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)

[演示视频](#demo) · [视觉预览](#-视觉预览) · [核心亮点](#-核心亮点) · [系统架构](#-系统架构) · [定量评测](#-定量评测与消融结果) · [HF 模型库](#-hugging-face-jepa-模型库) · [快速开始](#-快速开始) · [四通道真机总线](#-多具身硬件总线与-sim2real-真机) · [JEPA v2 训练](#-kinesis-jepa-v2-对比评测与稳健训练) · [API 速查](#-rest--websocket-接口速查) · [引用](#-引用)

</div>

---

Kinesis 默认在本地运行，体验仿真无需连接实体机器人或配置云端 API 密钥。首次启动会下载模型。安装后运行 `./run.sh`，在[工作台](http://127.0.0.1:8790/)选择 **② 半途打断** 或 **④ 物理扰动**。

<a id="demo"></a>

## 🎬 工作台演示

<p align="center">
  <a href="https://islinxu.github.io/Kinesis/?lang=zh#demo">
    <img src="./docs/assets/kinesis_demo_preview.gif" alt="Kinesis 1080p Code2Video v3 与仿真工作台演示预览" width="92%" />
  </a>
  <br />
  <sub>
    <b>前往 <a href="https://islinxu.github.io/Kinesis/?lang=zh#demo">项目主页</a> 在线观看与章节跳转</b> ·
    🎬 <a href="./docs/assets/kinesis_demo.mp4"><b>完整 Code2Video v3 演示片（56 秒 · 1080p · 配音版）</b></a> &nbsp;|&nbsp;
    🖥️ <a href="./docs/assets/kinesis_workbench_demo.mp4"><b>仿真 3D 工作台与评测台录屏（49 秒 · 1080p）</b></a>
    <br />
    <i>机械臂按仿真控制步逐帧录制，其他机器人操作和评测台缓存轨迹回放采用实时录屏。</i>
  </sub>
</p>

| 主片时间 | 看点 |
| --- | --- |
| 00:04 | 模拟语音打断、改抓绿瓶、腕部相机回放 |
| 00:15.5 | 红杯移位，动态障碍进入机械臂运动路径 |
| 00:27 | DexHand 手势、Microduck、Go2 地形切换 |
| 00:42 | 评测台回放已保存的双视角视频与三维轨迹 |

[中文字幕](./docs/assets/kinesis_demo.zh.srt) · [录制脚本](./tools/code2video/record_workbench.py) · [画面变化检测](./tools/code2video/check_motion.py)

### JEPA v4.5 · 40 项 LIBERO 任务上的精细放置评测

三种策略共用每项任务的八个新布局（流 510–517）。首次达成是预先指定的主指标。达成后开爪保持五步、上撤五步，十步均达标才算持续成功。完整报告另含三条对照和扰动测试。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v4.1 ReviewServo | 214/320 | 175/320 | 34/80 | 36/64 |
| v4.4 Lifecycle | 204/320 | 188/320 | 41/80 | 45/64 |
| v4.5 Precision | 202/320 | 190/320 | 40/80 | 46/64 |

相对 Lifecycle，Precision 新增 12 次持续成功，丢失 10 次。按任务进行置换检验，相对两条基线的持续成功增益均未达到统计显著。搬运中强制开爪时，Precision 持续成功 10/80，Lifecycle 为 29/80，ReviewServo 为 28/80。

[查看 4,320 个回合](https://islinxu.github.io/Kinesis/jepa-v45/index.html) · [配对诊断](./benchmarks/JEPA_V45_PAIRED.md) · [逐起点 CSV](./benchmarks/results/v45/paired_diagnostics.csv)

### JEPA v4.4 · 40 项 LIBERO 任务上的抓取生命周期评测

每项任务使用八个新布局（流 490–497），各策略共用相同初态。首次达成是预先指定的主指标。达成后开爪保持五步、上撤五步，十步均达标才算持续成功。完整报告另含 v4.2 对照和消融实验。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v4.1 ReviewServo | 224/320 | 170/320 | 35/80 | 29/64 |
| v4.3 Causal | 195/320 | 181/320 | 36/80 | 42/64 |
| v4.4 Lifecycle | 217/320 | 196/320 | 41/80 | 44/64 |

ReviewServo 首次达成最多。Lifecycle 持续成功最多，比 ReviewServo 多 26 次，比 Causal 多 15 次。按任务进行置换检验，持续成功仅相对 ReviewServo 的增益达到统计显著，未作多重比较校正。奶油奶酪入篮任务通过空夹后重试，从 Causal 的 0/8 恢复到 8/8。

[查看 3,200 个回合](https://islinxu.github.io/Kinesis/jepa-v44/index.html) · [配对诊断](./benchmarks/JEPA_V44_REPORT.md) · [逐起点 CSV](./benchmarks/results/v44/paired_diagnostics.csv)

### JEPA v4.3 · 40 项 LIBERO 任务上的恢复时机评测

三种策略共用每项任务的八个新布局（流 470–477）。首次达成是预先指定的主指标。达成后开爪保持五步、上撤五步，十步均达标才算持续成功。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v4.1 ReviewServo | 217/320 | 178/320 | 36/80 | 33/64 |
| v4.2 PhysicalServo | 206/320 | 165/320 | 30/80 | 34/64 |
| v4.3 Causal | 195/320 | 182/320 | 42/80 | 40/64 |

相对 ReviewServo，v4.3 首次达成少 22 次，持续成功多 4 次。按任务进行置换检验，首次达成的下降达到统计显著，持续成功相对两条基线的增益均未达显著。开炉放壶的持续成功从 0/8 升至 8/8，奶油奶酪入篮从 8/8 降至 0/8。

[查看 2,480 个回合](https://islinxu.github.io/Kinesis/jepa-v43/index.html) · [配对诊断](./benchmarks/JEPA_V43_REPORT.md) · [逐起点 CSV](./benchmarks/results/v43/paired_diagnostics.csv)

### JEPA v4.2 · PhysicalServo 在 40 项 LIBERO 任务上的表现

每项任务使用八个新布局（流 450–457），各策略共用相同初态。首次达成后开爪保持五步、上撤五步，十步都达标才算持续成功。完整报告另含 v4.0 对照和消融实验。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.9 Adaptive | 221/320 | 182/320 | 34/80 | 36/64 |
| v4.1 ReviewServo | 228/320 | 183/320 | 35/80 | 36/64 |
| v4.2 PhysicalServo | 212/320 | 169/320 | 34/80 | 33/64 |

PhysicalServo 持续成功比 ReviewServo 少 14 次，比 Adaptive 少 13 次。其中 11 次净损失集中在炉面黑碗摆盘和奶油奶酪入碗两项任务。按任务进行配对置换检验，两组整体持续成功率差异均未达到统计显著。

[查看 2,560 个回合](https://islinxu.github.io/Kinesis/jepa-v42/index.html) · [配对诊断](./benchmarks/JEPA_V42_REPORT.md) · [逐起点 CSV](./benchmarks/results/v42/paired_diagnostics.csv)

### JEPA v4.1 · ReviewServo 在 40 项 LIBERO 任务上的表现

三种策略在每项任务的六个新布局上配对评测（流 430–435）。首次达成后开爪保持五步、上撤五步，十步均满足条件才算持续成功。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.9 Adaptive | 163/240 | 136/240 | 28/60 | 27/48 |
| v4.0 ContactServo | 155/240 | 133/240 | 25/60 | 29/48 |
| v4.1 ReviewServo | 165/240 | 138/240 | 28/60 | 28/48 |

与 ContactServo 相比，ReviewServo 新增 13 次持续成功、丢失 8 次。与 Adaptive 相比，新增 6 次、丢失 4 次。两组整体持续成功率差异均未达到统计显著。下层抽屉放碗并关屉任务从 ContactServo 的 0/6 恢复到 4/6，与 Adaptive 持平。

[查看 1,240 个回合](https://islinxu.github.io/Kinesis/jepa-v41/index.html) · [配对诊断](./benchmarks/JEPA_V41_REPORT.md) · [逐起点 CSV](./benchmarks/results/v41/paired_diagnostics.csv)

### JEPA v4.0 · ContactServo 在 40 项 LIBERO 任务上的表现

两种策略在每项任务的六个新布局上配对评测（流 410–415）。首次达成后开爪保持五步、上撤五步，十步均满足条件才算持续成功。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.9 Adaptive | 164/240 | 133/240 | 24/60 | 27/48 |
| v4.0 ContactServo | 158/240 | 132/240 | 21/60 | 29/48 |

与 Adaptive 相比，ContactServo 新增 6 次持续成功、丢失 7 次。长程任务净减 3 次，留出指令净增 2 次。FusionServo 同起点对照尚未完成。

[查看 960 个回合](https://islinxu.github.io/Kinesis/jepa-v40/ablation.html) · [配对诊断](./benchmarks/JEPA_V40_DIAGNOSTICS.md) · [逐起点 CSV](./benchmarks/results/v40/paired_diagnostics.csv)

### JEPA v3.9 · 三种策略在 40 项 LIBERO 任务上的表现

每项任务使用四个新布局（随机流 396 至 399），三种策略共用相同初态。首次达成后开爪，原地保持五步再上撤五步，十步均满足任务条件才算持续成功。本轮起点与 v3.8 原实验不同。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.6 FusionServo | 104/160 | 97/160 | 14/40 | 22/32 |
| v3.8 Hierarchy | 106/160 | 89/160 | 15/40 | 19/32 |
| v3.9 Adaptive | 110/160 | 90/160 | 17/40 | 19/32 |

与 FusionServo 相比，Adaptive 新增 8 次持续成功，丢失 15 次。与 Hierarchy 相比，新增 13 次，丢失 12 次。Adaptive 在长程任务上持续成功最多（17/40），FusionServo 在全部任务上持续成功最多（97/160）。整体持续成功率与两条基线的差异均未达统计显著。

[查看 160 组配对](https://islinxu.github.io/Kinesis/jepa-v39/index.html) · [消融与扰动](https://islinxu.github.io/Kinesis/jepa-v39/ablation.html) · [对比分析](./benchmarks/JEPA_V39_PAIRED.md) · [逐回合 CSV](./benchmarks/results/v39_paired/paired.csv)

### JEPA v3.8 · 三种策略在 40 项 LIBERO 任务上的表现

每项任务使用两个新布局（随机流 388、389），三种策略共用相同初态。首次达成后开爪，原地保持五步再上撤五步，十步均满足任务条件才算持续成功。本轮起点与 v3.7 原实验不同。

| 策略 | 首次达成 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.6 FusionServo | 50/80 | 44/80 | 5/20 | 10/16 |
| v3.7 SearchServo | 44/80 | 39/80 | 3/20 | 7/16 |
| v3.8 Hierarchy | 53/80 | 46/80 | 8/20 | 10/16 |

与 FusionServo 相比，Hierarchy 新增 8 次持续成功，丢失 6 次。长程任务净增的 3 次来自双杯摆放和双物入篮，Goal 净减 1 次。每项任务只有两个布局，整体相对两条基线的优势均未达到统计显著。

[查看 80 组配对](https://islinxu.github.io/Kinesis/jepa-v38/index.html) · [消融与扰动](https://islinxu.github.io/Kinesis/jepa-v38/ablation.html) · [对比分析](./benchmarks/JEPA_V38_PAIRED.md) · [逐回合 CSV](./benchmarks/results/v38_paired/paired.csv)

### JEPA v3.7 · 40 项 LIBERO 任务的三策略对照

三种策略均使用起点 40、45。FusionServo 的持续成功次数最多（50/80），SearchServo 为 38/80，差距的一半来自长程任务。持续成功要求开爪后连续 10 步达标。

| 控制器 | 首次成功 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.6 LearnedServo | 51/80 | 43/80 | 6/20 | 11/16 |
| v3.6 FusionServo | 56/80 | 50/80 | 9/20 | 11/16 |
| v3.7 SearchServo | 44/80 | 38/80 | 3/20 | 8/16 |

原实验共 400 回合，另补跑 120 个基线回合完成配对。原实验中的强制开爪测试显示，v3.7 开启纠偏后比关闭时多 6 次持续成功，均来自短任务。

[交互对照](https://islinxu.github.io/Kinesis/jepa-v37/index.html) · [消融与轨迹](https://islinxu.github.io/Kinesis/jepa-v37/ablation.html) · [实验分析](./benchmarks/JEPA_V37_REPORT.md) · [配对数据](./benchmarks/results/v37_paired/paired.csv)

### JEPA v3.6 · 四种控制器在 40 项 LIBERO 任务上的表现

FusionServo 在 80 个回合中首次达标 50 次（62.5%），其中 42 次（52.5%）在张开夹爪后连续 10 步保持达标。四种控制器在每项任务上使用相同起点 35 和 36，共运行 320 个仿真回合。

| 控制器 | 首次成功 | 持续成功 | 长程持续成功 | 留出指令持续成功 |
| --- | ---: | ---: | ---: | ---: |
| v3.5 PlacementServo | 37/80 | 37/80 | 3/20 | 0/16 |
| v3.5 OpenServo | 36/80 | 31/80 | 3/20 | 0/16 |
| v3.6 LearnedServo | 47/80 | 40/80 | 4/20 | 9/16 |
| v3.6 FusionServo | 50/80 | 42/80 | 4/20 | 8/16 |

与 LearnedServo 相比，FusionServo 的长程首次成功从 4 次增至 7 次，持续成功仍为 4/20。模板拟合时留出的指令中，持续成功从 9 次降至 8 次。另有 18 个强制空抓回合，FusionServo 重抓后持续成功 3/6，LearnedServo 为 1/6。

[交互明细](https://islinxu.github.io/Kinesis/jepa-v36.html) · [配对分析](./benchmarks/JEPA_V36_PAIRED.md) · [逐起点 CSV](./benchmarks/results/v36_paired/paired.csv) · [原版 v3.6 实验](./benchmarks/JEPA_V36_REPORT.md)

### JEPA v3.5 · 全部 40 项 LIBERO 任务

OpenServo 在 **37/80** 个仿真回合首次达标，其中 **33/80** 在张开夹爪后连续 10 步保持成功。另有 240 个消融和扰动回合。三种策略在模板训练留出的指令上均为 0/16。

| 控制器 | 起点 | 首次成功 | 持续成功 | 长程持续成功 |
| --- | --- | ---: | ---: | ---: |
| v3.4 适配基线 | 38、47 | 37/80 | 26/80 | 4/20 |
| v3.5 PlacementServo | 38、47 | 36/80 | 34/80 | 4/20 |
| v3.5 OpenServo | 37、46 | 37/80 | 33/80 | 3/20 |

只有前两行使用相同起点，超出 v3.4 原生 8 项的任务共用指令适配器。低位慢放方案在配对实验中将持续成功率提高了 10 个百分点。OpenServo 使用另一组起点，一个回合的差距不足以判断两个分支的优劣。

[OpenServo 完整栈](./benchmarks/JEPA_V35_REPORT.md) · [放置与恢复实验](./benchmarks/JEPA_V35_PAIRED.md) · [40 项逐任务 CSV](./benchmarks/results/v35/comparison.csv) · [项目主页](https://islinxu.github.io/Kinesis/?lang=zh#jepa-v35)

### JEPA v3.4 · 精细定位与重试

完整策略在 **23/24** 个回合首次达成 LIBERO 目标，其中 **18/24** 在张开夹爪后连续 10 步保持成功。五种配置各运行 8 项已知任务，每项使用相同的 3 个留出起点，共 120 个仿真回合。

| 控制策略 | 首次成功 | 持续成功 |
| --- | ---: | ---: |
| v3.3 固定门控 / 自适应门控 | 5/24 · 4/24 | 未测量 |
| v3.4 完整策略 | **23/24** | **18/24** |
| v3.4 粗定位 | 16/24 | 15/24 |
| v3.4 关闭重试 | 18/24 | 13/24 |

两版的起点、输入与步数上限均不同。按旧版上限截断 v3.4 的完成时间，仍有 **21/24** 成功。这项统计只检查步数影响，跨版本结果不能当作同起点配对实验。

[评测协议与结果](./benchmarks/JEPA_V34_REPORT.md) · [逐任务对照](./benchmarks/results/v34/comparison.csv) · [项目主页](https://islinxu.github.io/Kinesis/?lang=zh#jepa-v34)

### 运行时与实验进展

- **控制与视觉同步**。悬停在工作台频率指示器上查看周期和耗时。通过 `GET /v1/state` 读取 `control_timing` 和 `control_seq`。[架构说明](./ARCHITECTURE.md)介绍了相机帧对齐、Franka 反馈和断连处理。
- **默认模型**。仓库附带 JEPA v2 权重。仿真中的视觉 MPC 重排默认关闭（`visual_mpc_weight = 0.0`）。视频每秒仿真时间渲染 30 帧，实际控制频率由运行时单独测量。
- **仿真实验**。从[七域候选模型](./benchmarks/JEPA_V3_REPORT.md)与[动作对比实验](./benchmarks/JEPA_V3_CONTRAST_REPORT.md)到 [v3.1 闭环控制](./benchmarks/JEPA_V31_REPORT.md)、[v3.2 接触反馈](./benchmarks/JEPA_V32_REPORT.md)和 [v3.3 恢复策略](./benchmarks/run_v33.py)。全部 8 套已训练 JEPA 权重（v2、v3、v3.1/v3.2/v3.3 及 M0–M2 消融）已公开托管于 [Hugging Face 模型库](#-hugging-face-jepa-模型库)，原始训练数据需自行准备。

[v3.3 配对评测](./benchmarks/JEPA_V33_REPORT.md)覆盖 8 个任务，每个任务使用 3 个初始状态。固定门控完成 5/24，直接策略完成 3/24。自适应门控开启和关闭恢复时均完成 4/24，逐回合成败也完全相同。[对照数据](./benchmarks/results/v33/paired.csv)


---

## ✨ 视觉预览

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./docs/assets/studio_overview.png" alt="Kinesis 3D PBR Studio Overview" />
      <br />
      <sub><b>HDRI PBR 3D 具身交互台</b>：7-DOF Franka Panda + 5 指灵巧手 + 15-DOF NVIDIA Microduck 小黄鸭 + 宇树 Go2 + ZED 2i 双视角光学台</sub>
    </td>
    <td width="50%" align="center">
      <img src="./docs/assets/dexhand_microduck_closeup.png" alt="Dexterous Hand and NVIDIA Microduck Closeup" />
      <br />
      <sub><b>零穿模 5 指灵巧手 × NVIDIA Microduck 同台协同</b>：9 种语义手势实时力控反馈 + 小黄鸭双足步态/凝视/双向让位避障联动</sub>
    </td>
  </tr>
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
| **🎙️ Omni 全双工语音收发** | 实时 `/ws` 语音基准 **`25/26 (96.2%)`**：集成 **`Earlybird-29M`**（16.8 MB 4-bit，80 ms 步长）+ **`Faster-Whisper`** + 320 ms 预缓冲自适应 VAD + 自回声抑制 + 否定词防误停（`"don't stop"` / `"别停下"`）+ `0.36 ms` WS 打断取消 + 本地 16 kHz TTS（`/v1/tts`） | [`rua/omni_duplex.py`](./rua/omni_duplex.py)<br/>[`rua/voice_duplex.py`](./rua/voice_duplex.py)<br/>[`rua/earlybird_asr.py`](./rua/earlybird_asr.py) |
| **🧠 稳健版 Kinesis-JEPA v2** | **EMA + Full-Rank VICReg** + **Roll-JEPA $4\times 4$ BPTT** + **ZT-CTA** + **Latent Coasting**（`5.93M` 参数、Apple MPS **`4.06 ms` / `246.3 Hz`**）：`cos(t+16) = 0.9758`、有效秩 **`24.95`**（M1 的 **5.6×**）、Surprise AUC **`0.9976`**、未见反义动词 **`58.3%`**、20% 黑帧+噪声下 **`0.0 pp`** 零掉点 | [`jepa_lab/models.py`](./jepa_lab/models.py)<br/>[`jepa_lab/train_robust_v2.py`](./jepa_lab/train_robust_v2.py)<br/>[`rua/jepa.py`](./rua/jepa.py) |
| **🛡️ 抗噪声感知与混沌安全** | **3D 卡尔曼目标跟踪** + **速度对齐各向异性椭球 CBF** + **Microduck 双向让位** + **满区自动腾挪**：传感器强噪声成功率 **`35.0% → 91.7%`**（丢帧崩溃 `0.0%`）；百轮混沌压力测试中碰撞、穿模、重叠放置全部降至 **`0.0%` (`0/100`)** | [`rua/agent.py`](./rua/agent.py)<br/>[`rua/grounding.py`](./rua/grounding.py)<br/>[`rua/memory.py`](./rua/memory.py) |
| **⚡ 本地五大基础模型中心** | 零云端 API Key 全本地自动热加载 **5/5 模型**：`DINOv2-small`（MPS `43.5 FPS`）+ `Kinesis-JEPA v2`（`246 Hz`）+ `Grounding-DINO-tiny`（172M，`1.02 cm` 反投影误差）+ `Earlybird-29M`（4-bit）+ `Faster-Whisper-tiny`（int8），支持 `/v1/config` 热切外部 OpenAI 兼容 VLM/LLM | [`rua/real_models.py`](./rua/real_models.py)<br/>[`rua/llm_bridge.py`](./rua/llm_bridge.py) |
| **🤖 四通道硬件总线 × 6 大地形** | 向后兼容的四通道 DAL，支持并发控制、四端同步硬件急停与 6 大解析高度场地形 $h(x,y)$：<br/>• **Ch-1 机械臂**：Franka Panda/FR3 UDP (`:9100`) · LeRobot SO-100 串口 · UR3e/5e TCP<br/>• **Ch-2 灵巧手**：Inspire RH56 Modbus-RTU · LEAP 16-DOF Dynamixel 2.0 · Unitree Dex3 (`:9205`)<br/>• **Ch-3 桌面双足**：**Pollen / NVIDIA Microduck (15-DOF)** UDP & Feetech STS3215 (`:9200`) · Reachy Mini<br/>• **Ch-4 四足机器狗**：**宇树 Unitree Go2 (12-DOF)** & **B2** SDK2/DDS-UDP (`:9215`) | [`rua/real_robots.py`](./rua/real_robots.py)<br/>[`rua/dexterous_hand.py`](./rua/dexterous_hand.py)<br/>[`rua/desktop_robots.py`](./rua/desktop_robots.py)<br/>[`rua/quadruped_robot.py`](./rua/quadruped_robot.py)<br/>[`rua/terrains.py`](./rua/terrains.py) |
| **📷 Sim2Real 双视角与 99 项评测** | WebGL2 实拍 HDRI + 13.4 万面 Franka CAD + 同步双视角摄像头，一键切入 WebRTC / OpenCV USB·RTSP / RealSense D435i，以及 **99 项 MuJoCo 任务** 在线可视化回放台 | [`web/renderer3d.js`](./web/renderer3d.js)<br/>[`rua/real_cameras.py`](./rua/real_cameras.py)<br/>[`web/benchmark_lab.js`](./web/benchmark_lab.js) |

---

## 🏗️ 系统架构

<p align="center">
  <a href="./docs/assets/system_architecture.svg">
    <img src="./docs/assets/system_architecture.png" alt="图 1：Kinesis RUA v2 分层全双工世界模型具身机器人智能体系统架构" width="100%" />
  </a>
  <br />
  <sub>
    <i>无损矢量源文件：<a href="./docs/assets/system_architecture.svg"><code>docs/assets/system_architecture.svg</code></a>（点击架构图可无损缩放）· 详细形式化定义与 Sim2Real 演进路径见 <a href="./ARCHITECTURE.md"><code>ARCHITECTURE.md</code></a>。</i>
  </sub>
</p>

| 层级 | 核心组件 | 控制频率 / 时延 | 数学角色与关键闭环接口 |
| :--- | :--- | :---: | :--- |
| **Layer I · Omni 全双工交互层** | `Earlybird-29M` · `Faster-Whisper` · 自适应 VAD · 回声/否定防护 · 本地 16 kHz TTS | `80 ms` 步长 · `0.36 ms` WS 取消（`< 20 ms` SLA） | 将流式部分词元 $u_{1:t}$ 实时仲裁为 `HARD_STOP`、`BARGE_IN`、`READ_ONLY_QA` 或 `MULTI_TASK`，经右侧 `< 20 ms` 硬件急停专线直通底层 |
| **Layer II · 双速具身智能体** | System 1 反射环（3D 卡尔曼 + 椭球 CBF）· System 2 `EmbodiedGrounder` / HTN-VLM / 满区腾挪 / 验真恢复 · 主动记忆 $\mathcal{M}_t$ | `< 50 ms` S1 · 异步 S2 | 将毫秒级防滑/避障/副设备协同与指代空间接地、满区占坑清理、后置物理验真及跨任务经验蒸馏解耦 |
| **Layer III · JEPA v2 世界模型** | 5/5 本地基础模型中心（`DINOv2` · `Kinesis-JEPA v2` · `Grounding-DINO` · ASR）· Latent Coasting · SE(3) CEM MPC | `246.3 Hz`（MPS `4.06 ms`）· `25 Hz` MPC | 在非坍塌双视角潜空间执行 Roll-JEPA $4\times 4$ 滚动推演 $\hat{z}_{t+1:t+16} = P_\phi(z_t, a)$、ZT-CTA 目标合成 $z_{\text{goal}} = z_t + \hat{m}(z_t, u)$、惊奇度 $\mathcal{E}_t$ 评估与滚动时域控制 $a_t^*$ |
| **Layer IV · 四通道 DAL 与多地形** | Ch-1 机械臂 · Ch-2 灵巧手 · Ch-3 Microduck · Ch-4 宇树 Go2/B2 · 双视角 RGB-D 与 6 大地形 | `50 Hz` HIL UDP（`0.097 ms` RTT） | 经速度/力控/电子围栏安全钳位后分发至四通道真机与 6 大解析同步地形高度场 $h(x,y)$，并支持四端同步硬件急停与 25 Hz 感知回传 |

<details>
<summary><b>📐 展开可编辑 Mermaid 架构源码</b></summary>

```mermaid
flowchart TB
    subgraph L1["Layer I · Omni 全双工语音收发与预测式流式 ASR"]
        ASR["Earlybird-29M (80ms 4-bit) · Faster-Whisper (ZH/EN) · 320ms 预缓冲 VAD"]
        Arb["否定与回声安全仲裁器: HARD_STOP (<20ms) | BARGE_IN | READ_ONLY_QA | MULTI_TASK"]
        TTS["本地 16 kHz 流式 TTS (/v1/tts) 与 0.36ms 打断缓冲清空"]
        ASR --> Arb --> TTS
    end

    subgraph L2["Layer II · 双速具身智能体与主动 3D 时空记忆"]
        S1["System 1 反射环 (<50ms)<br/>3D 卡尔曼跟踪 · 椭球 CBF · Microduck 双向让位 · 防滑护栏"]
        S2["System 2 接地、规划与验真恢复 (Async)<br/>EmbodiedGrounder · 满区自动腾挪 · HTN/VLM · 惊奇度反思"]
        Mem["主动具身记忆 ℳ_t<br/>3D 物体轨迹账本 · 时空关键帧 · 蒸馏安全先验"]
        S1 <--> S2
        S2 <--> Mem
    end

    subgraph L3["Layer III · Kinesis-JEPA v2 世界模型与 5/5 本地基础模型中心"]
        Hub["本地基础模型中心 (Apple MPS / CUDA / CPU)<br/>DINOv2-small · Kinesis-JEPA v2 (4.06ms) · Grounding-DINO · Earlybird-29M · Faster-Whisper"]
        MPC["EMA+VICReg 编码器 → Roll-JEPA 4×4 BPTT + ZT-CTA + 黑帧潜空间滑行<br/>SE(3) CEM MPC (K=64, H=8) + 视觉惊奇度 ℰ_t 安全门 (AUC 0.9976)"]
        Hub --> MPC
    end

    subgraph L4["Layer IV · 四通道多具身 DAL 与 6 大多地形 Sim2Real"]
        Ch1["Ch-1 机械臂<br/>Franka 7-DOF · SO-100 · UR5e (:9100)"]
        Ch2["Ch-2 灵巧手<br/>Inspire RH56 · LEAP 16-DOF · Dex3 (:9205)"]
        Ch3["Ch-3 桌面双足<br/>Pollen/NVIDIA Microduck 15-DOF · Reachy (:9200)"]
        Ch4["Ch-4 四足机器狗<br/>宇树 Unitree Go2 12-DOF · B2 SDK2/DDS (:9215)"]
        Cam["双视角视觉与 6 大物理地形 h(x,y)<br/>HDRI WebGL2 · WebRTC · OpenCV · RealSense D435i"]
    end

    L1 -->|"意图流 u_{1:t}"| L2
    L2 -->|"技能目标 (z_goal, u, constraints)"| L3
    L3 -->|"安全钳位动作 a_t*"| L4
    L4 -.->|"25 Hz 闭环感知 o_t 与惊奇度 ℰ_t"| L3
    L4 -.->|"状态回传"| L1
    L1 == "四通道同步硬件急停 (<20ms)" ==> L4
```

</details>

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
| **Official LIBERO（严格视觉+本体状态控制）** | 40 BDDL 任务 | 旧版状态辅助结果不适用 | **待重新评测** | — | 新控制器拒绝读取 BDDL 目标和 MuJoCo 物体坐标 |

> 历史汇总包含使用仿真状态的 LIBERO 控制器。严格视觉与本体状态协议下的 40 项任务尚待复测，因此暂不汇总整体成功率。

### 2. 反刷分与强噪声蒙特卡洛压力基准（三阶段验收对比）

全程保持评测脚本 [`benchmarks/run_adversarial_stress_bench.py`](./benchmarks/run_adversarial_stress_bench.py) **字节级零修改**（`seed = 20261219`），并同步验证 [`benchmarks/run_rua_agent_bench.py`](./benchmarks/run_rua_agent_bench.py) **18/18（100.0%）零回归**（完整报告见 [`benchmarks/ADVERSARIAL_STRESS_REPORT.md`](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)）：

| 压力维度 / 关键指标 | 基线 (Before) | 第一轮 (P0–P2) | 第二轮 (Final) | 总提升 | 核心工程根因 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **支柱 1 · 传感器噪声平均成功率 ($\sigma=1.5\text{–}3.5\text{ cm}$)** | `35.0%` | `80.0%` | **`91.7%`** | **+56.7 pp** | `L3 10% → 90%`（**9×**）；障碍穿模与易碎跌落均为 `0.0%` |
| **支柱 1 · 遮挡丢帧 `KeyError` 崩溃率** | `40%–90%` | `0.0%` | **`0.0%`** | **-90.0 pp** | 3D 卡尔曼目标跟踪 + 遮挡历史位姿保持 |
| **支柱 2 · 32 题 OOD 开放口语（本地 → DeepSeek V4.1-Flash）** | `18.8%` (`6/32`) | `25.0%` (`8/32` 本地) | **`62.5%` (`20/32` DeepSeek)** | **2.5× (+43.7 pp)** | `parse_misses=0`、`hallucinated_acts=0`；多模态 + 语音闭环 **`6/6 (100%)`** |
| **支柱 3 · 百轮极端混沌严格成功率（目标达成）** | `33.0%` (`82%`) | `61.0%` (`69%`) | **`71.0%` (`79%`)** | **+38.0 pp** | `A 100%`、`B 80%`（`RawGoal 100%`）、`C 80%`、`D 0→24%` |
| **支柱 3 · 机械臂 ↔ Microduck 碰撞率 (`duck_col`)** | `22.0%` (`44%` C/D) | `0.0%` | **`0.0%` (`0/100`)** | **-22.0 pp** | Microduck 实时并入 JEPA MPC 动态障碍 + 双向让位 |
| **支柱 3 · 高速障碍物穿模率 (`obs_pen`)** | `21.0%` (`72%` D) | `4.0%` | **`0.0%` (`0/100`)** | **-21.0 pp** | 速度对齐各向异性椭球 CBF + 侧向避让 + 跳变重置 |
| **支柱 3 · 满区重叠放置冲突率 (`crowd_ov`)** | `31.0%` (`96%` B) | `0.0%` | **`0.0%` (`0/100`)** | **-31.0 pp** | 两阶段内缩空位搜索 + `evict_from_zone` 自动腾挪 |
| **支柱 4A · 纯视觉 Grounding-DINO（零 3D 坐标）** | `100%` / `83.3%` | `100%` / `83.3%` | **`100%` / `83.3%`** | `0.0 pp` | 干净 `1.02 cm` / 退化 `1.53 cm` 射线反投影定位误差 |
| **支柱 4B · 视觉+本体状态 JEPA v2 LIBERO（干净 / 退化）** | `25.0%` / `0.0%` | `25.0%` / `0.0%` | **`37.5%` / `37.5%`** | **+37.5 pp** | 20% 黑帧 + $\sigma=18$ 噪声下 **追平干净视觉（`0.0 pp` 掉点）** |

### 3. Kinesis-JEPA v2 四模型受控消融与域随机化稳健重训

全程**禁用 3D 物体真值坐标**（严格隔离评估初始态 `3, 9`，完整报告见 [`benchmarks/JEPA_ABLATION_REPORT.md`](./benchmarks/JEPA_ABLATION_REPORT.md) 与 [`benchmarks/ADVERSARIAL_STRESS_REPORT.md`](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)）：

| 模型对比 | 参数量 | `cos(t+16)` ↑ | `rel_L2(t+16)` ↓ | `EffRank` ↑ | 验证动作 MAE ↓ | Surprise AUC ↑ | 反义动词零样本 ↑ | 干净 / 退化 LIBERO ↑ | MPS 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0 · Kinesis Online Linear** | `0.36M` | `0.5625` | `1.5841` | `24.60` *(固定)* | `0.1840` | `0.7517` | `0.0%` | `0.0%` / `0.0%` | `1.29 ms` |
| **M1 · Roll-JEPA** (`4×4` BPTT · 无EMA) | `2.84M` | `0.9561` | `0.2698` | `4.48` ⚠️ | `0.1190` | `0.9756` | `0.0%` | `12.5%` / — | `3.00 ms` |
| **M2 · OpenSolved-JEPA** (ZT-CTA) | `4.53M` | `0.8837` | `0.4561` | `7.01` | `0.1325` | `0.9601` | `16.7%` | `0.0%` / — | `7.61 ms` |
| **M3 · Kinesis-JEPA v2** *(初版)* | `5.93M` | `0.9751` | `0.1692` | `19.87` | `0.0994` | `0.9224` | `50.0%` | `25.0%` / `0.0%` | `4.06 ms` |
| **M3 · Kinesis-JEPA v2 稳健版（已升格 ★）** | **`5.93M`** | **`0.9758` ★** | **`0.1213` ★** | **`24.95` ★ (5.6× M1)** | **`0.0750` ★** | **`0.9976` ★** | **`58.3%` ★** | **`37.5%` / `37.5%` ★** | **`4.06 ms` (`246 Hz`)** |

### 4. 全双工语音收发闭环验证（`25/26 = 96.2%`）

基于真实 16 kHz PCM 音频与 `/ws` 实时流验证（详见 [`benchmarks/VOICE_DUPLEX_REPORT.md`](./benchmarks/VOICE_DUPLEX_REPORT.md)）：
- **V1 自适应声学 VAD（`5/5`）**：320 ms 预缓冲防起音截断、动态底噪自适应、脉冲误触过滤、播报中 `80 ms` 真实人声打断与智能端点检测（提速 `320 ms`）。
- **V2 实时 `/ws` 音频流识别（`5/6`）**：`Earlybird-29M` 英文流式识别（`24.1 ms / 80 ms`）+ `Faster-Whisper` 中文流式分片 + 服务端连续原始 PCM16 自动起止。
- **V3 否定词门控与自回声抑制（`5/5`）**：保护 `"don't stop"` / `"别停下手里的活"`（`0.09 ms`）、免疫前瞻预测停顿词并彻底阻断自播报回声死循环。
- **V4 全双工打断（`4/4`）**：**`0.36 ms` WS RTT**（后端取消仅 `0.003 ms`）、过期 `gen_id` 竞态免疫与礼貌延迟播报。
- **V5–V6 并发问答与本地 16 kHz TTS（`6/6`）**：任务不停机并发问答、多具身语音指令复用、`/v1/tts` LRU 热缓存（`0.01 ms`）、WebAudio WS 推送及 `4/4` 声学回环可懂度校验。

### 5. 内置 5 组系统基准与 18 场景回归验证

完整数据见 [`benchmarks/BENCHMARK_REPORT.md`](./benchmarks/BENCHMARK_REPORT.md)：
- **RUA 智能体 18 场景全量回归**：**`18/18 (100.0%)`**（`benchmarks/run_rua_agent_bench.py`）
- **LIBERO 风格操控与动态避障消融**：`10/10 (100%)`，平均落点误差 `11.0 mm`，最小避障净空 `+36.1 mm`（0 穿入）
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
- **🦾 3D 具身交互台**：`http://127.0.0.1:8790`（体验双视角 PBR、全双工语音打断、5 指灵巧手、NVIDIA Microduck、宇树 Go2、6 大地形与真机热接入）
- **📊 Benchmark 在线评测台**：`http://127.0.0.1:8790/#benchmarks`（查看/实时运行 99 项官方 MuJoCo 基准与 **JEPA v2 四模型消融对比 & ZT-CTA 切空间探针**）

> **提示**：首次加载 Hugging Face 开源模型（`facebook/dinov2-small`、`IDEA-Research/grounding-dino-tiny`、`sahilmahendrakar/Earlybird-29M`、`Systran/faster-whisper-tiny`）会自动缓存到本地；已升格的稳健生产权重 `jepa_lab/checkpoints/kinesis_jepa_v2.pt` 已随仓库提供，启动后即自动热加载。

### 3. 运行全链路验证与基准测试

```bash
# 全链路回归验证（JEPA MPC、Omni 全双工、HTTP/WS、HIL、5 大模型与四通道多具身）
python3 tests/verify_rua.py
python3 benchmarks/run_rua_agent_bench.py

# 内置 5 组定量基准与全双工语音收发闭环基准
python3 benchmarks/run_benchmarks.py
python3 benchmarks/run_voice_duplex_bench.py

# 反刷分强噪声蒙特卡洛压力基准（4 大支柱，原样零改动脚本）
python3 benchmarks/run_adversarial_stress_bench.py --workers 8

# （可选）全量 99 项官方 MuJoCo 具身基准（需安装 mujoco / gymnasium-robotics / metaworld / robosuite / LIBERO）
python3 benchmarks/official/run_full_official_benchmarks.py --suites all
```

---

## 🦾 多具身硬件总线与 Sim2Real 真机

Kinesis 提供 **4 套独立可本地实测的硬件在环（HIL）UDP 协议网桥**，与真实物理串口/TCP/RS485/DDS 驱动共享同一套安全护栏与 **四通道全局同步硬件急停**（详见 [`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)）：

```bash
# 终端 1：Ch-1 Franka Emika Panda / FR3 7-DOF 机械臂 HIL 网桥 (udp://127.0.0.1:9100)
python3 tools/hil_robot_bridge.py --host 127.0.0.1 --port 9100

# 终端 2：Ch-2 5 指仿生灵巧手（Inspire RH56 / LEAP 16-DOF / Unitree Dex3）HIL 网桥 (udp://127.0.0.1:9205)
python3 tools/hil_dexhand_bridge.py --host 127.0.0.1 --port 9205

# 终端 3：Ch-3 Pollen / NVIDIA Microduck 15-DOF 桌面机器人 HIL 网桥 (udp://127.0.0.1:9200)
python3 tools/hil_microduck_bridge.py --host 127.0.0.1 --port 9200

# 终端 4：Ch-4 宇树 Unitree Go2 / B2 12-DOF 机器狗 SDK2/DDS HIL 网桥 (udp://127.0.0.1:9215)
python3 tools/hil_unitree_bridge.py --host 127.0.0.1 --port 9215
```

在 Studio 右侧 **「真实模型 & 硬件」** 面板即可一键连接上述四端网桥或切换至实体硬件驱动（LeRobot SO-100、UR5e、Inspire RS485、LEAP Dynamixel 2.0、Open Duck Mini Feetech STS3215、宇树 SDK2），以及本机/USB/iPhone WebRTC、OpenCV RTSP 或 Intel RealSense D435i 真实摄像头。

---

## 🤗 Hugging Face JEPA 模型库

全部 8 套已训练的 **Kinesis-JEPA** 模型（旗舰生产版 `v2`、跨本体 7 域 `v3`、闭环控制 `v3.1` / `v3.2` / `v3.3` 以及四模型受控消融 `M0`–`M2`）均已公开托管至 [Hugging Face (`gatilin`)](https://huggingface.co/gatilin)，每个仓库同时提供**原生 PyTorch (`.pt`)** 与 **`Safetensors` (`model.safetensors`)** 双格式权重、`config.json` 与完整 Model Card：

| 模型仓库 | 版本 / 角色 | 参数量 | 一键下载直链 | 核心实测亮点 |
| :--- | :--- | :---: | :---: | :--- |
| [**`gatilin/Kinesis-JEPA-v2`**](https://huggingface.co/gatilin/Kinesis-JEPA-v2) | **旗舰生产版 (M3 Robust)** | `5.93M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v2/resolve/main/kinesis_jepa_v2.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v2/resolve/main/model.safetensors) | `cos(t+16)=0.9758` · `EffRank=24.95` · `Surprise AUC=0.9976` · 20% 黑帧+噪声下 `0.0 pp` 零掉点（`37.5%` LIBERO SR）；附 `m3_kinesis_jepa_v2_clean.pt` |
| [**`gatilin/Kinesis-JEPA-v3`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3) | **跨本体 7 域 Sim+Real (v3)** | `11.76M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3/resolve/main/v3_contrast.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3/resolve/main/model.safetensors) | `78,893` 帧（4 真机 + 3 仿真域）；对比版真机 `EffRank=18.90`、16 步动作辨别胜率 `74.3%`；附 `v3_candidate.pt` 与 `v3_control.pt` |
| [**`gatilin/Kinesis-JEPA-v3.1`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3.1) | **4-Tick 反馈控制 (v3.1)** | `12.52M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.1/resolve/main/v31.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.1/resolve/main/model.safetensors) | 冻结 `v3_contrast` + `0.76M` `ControlHeads`；4-tick EEF 误差 `3.28 mm` · 开度 MAE `1.48 mm` · 逆动力学夹爪精度 `98.9%` |
| [**`gatilin/Kinesis-JEPA-v3.2`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3.2) | **触觉 DAgger + 3 头集成 MPC** | `0.33M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.2/resolve/main/v32.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.2/resolve/main/model.safetensors) | 基于冻结 `v3.1` 的触觉残差策略与 3 头集成前向预测；独立配对 LIBERO MPC `4/24 (16.7%)`、接触后抬升 `15/27` |
| [**`gatilin/Kinesis-JEPA-v3.3`**](https://huggingface.co/gatilin/Kinesis-JEPA-v3.3) | **7 阶段 + 物体动力学 MPC** | `0.46M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.3/resolve/main/v33.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-v3.3/resolve/main/model.safetensors) | 2 轮 DAgger 7 阶段估计 + 接触缩放 3 头物体动力学（固定门控 LIBERO `5/24`）；附 `variants/v33_round1.pt` |
| [**`gatilin/Kinesis-JEPA-M1-RollJEPA`**](https://huggingface.co/gatilin/Kinesis-JEPA-M1-RollJEPA) | 受控消融 (`M1`) | `2.84M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-M1-RollJEPA/resolve/main/m1_roll_jepa.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-M1-RollJEPA/resolve/main/model.safetensors) | `h=4×4` BPTT 无 EMA/VICReg 消融对照（`Surprise AUC=0.9756`、`EffRank=4.48`、LIBERO `12.5%`） |
| [**`gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA`**](https://huggingface.co/gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA) | 受控消融 (`M2`) | `4.53M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA/resolve/main/m2_open_solved_ztcta.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-M2-OpenSolved-ZTCTA/resolve/main/model.safetensors) | ZT-CTA 零模板切空间对齐 + 4-Slot Intent Actor + 单步预测器（`16.7%` 未见反义动词辨别） |
| [**`gatilin/Kinesis-JEPA-M0-OnlineLinear`**](https://huggingface.co/gatilin/Kinesis-JEPA-M0-OnlineLinear) | 受控消融 (`M0`) | `0.36M` | [`.pt`](https://huggingface.co/gatilin/Kinesis-JEPA-M0-OnlineLinear/resolve/main/m0_online_linear.pt) · [`safetensors`](https://huggingface.co/gatilin/Kinesis-JEPA-M0-OnlineLinear/resolve/main/model.safetensors) | 固定半正交 QR 编码 + 1 步线性视觉转移基线（MPS `1.29 ms` / `775 Hz`） |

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

## 🧪 Kinesis-JEPA v2 对比评测与稳健训练

如需复现 `M0 / M1 (Roll-JEPA) / M2 (OpenSolved ZT-CTA) / M3 (Kinesis-JEPA v2)` 全套受控消融训练，或运行域随机化抗黑帧稳健重训：

```bash
# 1. 采集真实双视角 MuJoCo LIBERO + 双向动词位移数据集
python3 jepa_lab/dataset.py

# 2. 在 MPS/CUDA 上训练全部 4 模型并执行四维消融 + 视觉+本体状态闭环 LIBERO 评测
python3 jepa_lab/train_and_eval.py

# 3. 域随机化视觉不变性稳健重训（严格隔离评估初始态）
python3 jepa_lab/train_robust_v2.py --epochs=45
```

---

## 🎬 Code2Video v3 与仿真工作台录屏流水线

在 macOS 上安装 Google Chrome 和 Daniel 英文语音，准备至少三条评测轨迹缓存，安装项目依赖后运行以下命令。

```bash
# 1. 通过 Chrome Metal WebGL2 + CDP 实机录制 4 段 3D 工作台与 /#benchmarks 演示片段
python3 -m pip install playwright imageio-ffmpeg scipy
python3 -m tools.code2video.record_workbench

# 2. 剪辑录屏并混合英文旁白（macOS，Daniel 语音）
python3 -m tools.code2video.pipeline_v3 --crf 18
python3 -m tools.code2video.check_motion docs/assets/kinesis_workbench_demo.mp4
```

---

## 📡 REST & WebSocket 接口速查

| 端点 | 方法 | 说明 |
| :--- | :---: | :--- |
| `/ws` | `WS` | 25 Hz 实时状态流、流式 `Earlybird-29M` PCM 音频分片、语音打断、WebAudio TTS 推送与四通道设备控制 |
| `/v1/state` · `/v1/skills` | `GET` | 当前完整多具身/JEPA/记忆状态快照与已注册具身技能表 |
| `/v1/config` | `GET/POST` | 热切换本地规划器与外部 OpenAI 兼容 VLM/LLM、调整 JEPA MPC 与语音全双工超参数 |
| `/v1/models` · `/v1/models/load` | `GET/POST` | 查看与按需热加载本地 5/5 基础模型 |
| `/v1/vision/frame` · `/v1/vision/detect` | `POST` | DINOv2 + Kinesis-JEPA v2 双视角实时编码/惊奇度与 Grounding-DINO 开放词检测 |
| `/v1/jepa/benchmark` · `/v1/jepa/predict` | `GET/POST` | 获取四模型消融结果 & 在线触发 ZT-CTA 切空间反义动词探针与 16 步 rollout |
| `/v1/asr` · `/v1/tts` | `POST` | 统一本地端侧 ASR（`Earlybird-29M` / `Faster-Whisper`）与带 LRU 缓存的本地 16 kHz 中英文 TTS |
| `/v1/hardware` · `/v1/hardware/{robot,dexhand,desktop_robot,quadruped,camera}` | `GET/POST` | 扫描并热接入四通道多具身硬件与真实摄像头 |
| `/v1/dexhand/{state,command}` · `/v1/desktop_robot/{state,command}` · `/v1/quadruped/{state,command}` | `GET/POST` | 独立读取与并发控制灵巧手、NVIDIA Microduck 与宇树 Go2 |
| `/v1/terrain` | `GET/POST` | 在 6 大解析同步真实物理地形 $h(x, y)$ 间实时切换 |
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
│   ├── voice_duplex.py             # Layer 1 · 320ms 自适应 VAD、否定门控与自回声抑制
│   ├── earlybird_asr.py            # Layer 1 · Earlybird-29M 4-bit 80ms 预测式流式 ASR
│   ├── agent.py & grounding.py & memory.py   # Layer 2 · 双速规划器、卡尔曼/CBF 与 3D 记忆
│   ├── llm_bridge.py               # Layer 2 · 零依赖 OpenAI 兼容端点热切桥接
│   ├── jepa.py & real_models.py    # Layer 3 · JEPA CEM MPC 与 5/5 本地基础模型中心
│   ├── embodiment.py & franka_kinematics.py  # Layer 4 · 7-DOF Franka 解析 IK 与物理引擎
│   ├── real_robots.py & real_cameras.py      # Layer 4 · Ch-1 机械臂与真机双视角摄像头驱动
│   ├── dexterous_hand.py           # Layer 4 · Ch-2 Inspire RH56 / LEAP / Dex3 灵巧手驱动
│   ├── desktop_robots.py           # Layer 4 · Ch-3 Pollen/NVIDIA Microduck & Reachy 驱动
│   ├── quadruped_robot.py & terrains.py      # Layer 4 · Ch-4 宇树 Go2/B2 与 6 大物理地形 h(x,y)
│   └── runtime.py & ws_server.py & benchmark_manager.py
├── jepa_lab/                       # Kinesis-JEPA v2 对比评测与稳健训练实验台
│   ├── dataset.py                  # 双视角 MuJoCo LIBERO + 双向动词位移数据采集
│   ├── models.py                   # M0 线性 / M1 Roll-JEPA / M2 ZT-CTA / M3 Kinesis-JEPA v2 + Coasting
│   ├── train_and_eval.py           # 四模型 MPS 受控消融训练与视觉+本体状态闭环 LIBERO 评测
│   ├── train_robust_v2.py          # 域随机化视觉不变性稳健重训脚本
│   └── checkpoints/kinesis_jepa_v2.pt  # 已升格稳健生产权重 (5.93M, MPS 4.06ms, AUC 0.9976)
├── web/                            # HDRI PBR 3D Sim2Real Studio & 在线评测台前端
│   ├── index.html & style.css & app.js
│   ├── renderer3d.js               # Three.js WebGL2 PBR（Franka + 灵巧手 + Microduck + Go2 + 6 地形）
│   ├── benchmark_lab.js            # 99 项官方基准轨迹回放与 JEPA v2 消融探针面板
│   ├── assets/                     # 官方 Franka / Microduck / 宇树 Go2 CAD 网格与 HDRI 贴图
│   └── vendor/                     # 离线 Three.js 模块
├── tools/                          # 四通道 HIL UDP 协议网桥 & Code2Video 视频生成流水线
│   ├── hil_{robot,dexhand,microduck,unitree}_bridge.py
│   └── code2video/                 # Planner -> Coder -> Visual Critic 1080p 演示视频生成器
├── benchmarks/                     # 官方 99 项 MuJoCo、反刷分压力测试、全双工语音与内置 5 组基准
├── tests/verify_rua.py             # 全链路自动化回归测试套件
└── docs/                           # GitHub Pages 主页 (index.html)、多具身规格与视听资源
```

---

## 📚 延伸文档

- [项目主页（`docs/index.html` → GitHub Pages）](https://islinxu.github.io/Kinesis/?lang=zh)
- [Hugging Face JEPA 模型库（`gatilin/Kinesis-JEPA-*`，共 8 个模型）](https://huggingface.co/gatilin)
- [系统架构设计（`ARCHITECTURE.md`）](./ARCHITECTURE.md)
- [反刷分与强噪声蒙特卡洛压力评测报告（`benchmarks/ADVERSARIAL_STRESS_REPORT.md`）](./benchmarks/ADVERSARIAL_STRESS_REPORT.md)
- [全双工语音收发闭环验证报告（`benchmarks/VOICE_DUPLEX_REPORT.md`）](./benchmarks/VOICE_DUPLEX_REPORT.md)
- [全量 99 项官方 MuJoCo 基准评测报告（`benchmarks/OFFICIAL_BENCHMARK_REPORT.md`）](./benchmarks/OFFICIAL_BENCHMARK_REPORT.md)
- [Kinesis-JEPA v2 四模型对比评测与训练报告（`benchmarks/JEPA_ABLATION_REPORT.md`）](./benchmarks/JEPA_ABLATION_REPORT.md)
- [多具身设备接入规格（`docs/MULTI_EMBODIMENT_DEVICE_SPEC.md`）](./docs/MULTI_EMBODIMENT_DEVICE_SPEC.md)
- [系统五维定量基准与消融报告（`benchmarks/BENCHMARK_REPORT.md`）](./benchmarks/BENCHMARK_REPORT.md)

---

## 📝 引用

如果 **Kinesis** 对你的具身智能研究或机器人工程有所帮助，欢迎引用：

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

## 📄 开源协议

本项目基于 [Apache License 2.0](./LICENSE) 开源发布。


