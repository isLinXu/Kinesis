# Kinesis 多具身设备接入规格与集成说明（灵巧手 × 英伟达 Microduck 小黄鸭 × 桌面机器人）

本文档定义 **Kinesis** 在 7-DOF 机械臂与双视角 Sim2Real 架构之上，横向扩展接入**灵巧手**与**桌面机器人（重点支持英伟达 Isaac Lab / Open Duck Mini · Microduck 小黄鸭）**的设备矩阵、功能范围、接口兼容性规范与集成交付形态。

---

## 1. 对接设备类型矩阵（3 通道多具身硬件总线）

Kinesis 将设备抽象层（DAL）升级为**三通道并行硬件总线**（三类设备可同时在线、并发交互、共享全局安全急停）：

| 通道 | 设备类别 | 驱动标识 (`driver_id`) | 目标设备与自由度 | 物理通信协议 / 传输层 | 默认端点 / HIL 桥接 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ch-1** | 机械臂 | `sim_franka` / `franka_udp_bridge` / `lerobot_so100` / `ur5e_rtde` | Franka Panda/FR3 (7-DOF)、SO-100/101 (6-DOF)、UR3e/5e | UDP/JSON 50Hz、Feetech STS3215 USB 串口、URScript TCP | `udp://127.0.0.1:9100` (`tools/hil_robot_bridge.py`) |
| **Ch-2** | 灵巧手 | `sim_dexhand` | 内置 5 指 6-DOF 主动 / 12 关节耦合仿真灵巧手 | 内存零延迟闭环（支持热挂载至 Franka 末端法兰） | 内置 3D PBR 联控 |
| **Ch-2** | 灵巧手 | `inspire_rh56` | **因时机器人 Inspire RH56DFX / BFX**（6 主动 DOF，12 关节，带指尖力控） | **RS485 Modbus-RTU**（`0x10` 写寄存器 `0x05CE` 角度 / `0x05DA` 力阈，带 CRC-16）+ **UDP 网桥** | `udp://127.0.0.1:9205` / `/dev/cu.usbserial-*` (`tools/hil_dexhand_bridge.py`) |
| **Ch-2** | 灵巧手 | `leap_hand_dxl` | **LEAP Hand 16-DOF** 开源四指灵巧手（4×4 关节） | **Dynamixel Protocol 2.0** Sync-Write（`0x83`，addr `116`，CRC-16-IBM）+ **UDP 网桥** | `udp://127.0.0.1:9205` / `/dev/cu.usbserial-DXL0` |
| **Ch-2** | 灵巧手 | `unitree_dex3_udp` | **宇树 Unitree Dex3-1**（7-DOF 三指力控）/ ROS2-DDS 通用手 | JSON-UDP 实时网桥（对接 DDS / ROS2 Relay） | `udp://127.0.0.1:9205` |
| **Ch-3** | 桌面机器人 | `microduck_sim` | **英伟达 Microduck / Open Duck Mini 小黄鸭**（15-DOF：双足 10 + 颈头 4 + 可开合鸭嘴 1 + 双天线表情） | 内置 25Hz 双足相位步态 + 凝视 + 传感器物理孪生 | 工作台左侧实时 3D 渲染 |
| **Ch-3** | 桌面机器人 | `microduck_udp` | **Microduck (Pollen/HF RK3566)** & **Open Duck Mini v2 (Raspberry Pi + Isaac Lab ONNX RL 策略)** | **50Hz UDP/JSON 实时网桥**（下发 `[vx, vy, wz]`、15-DOF 关节、鸭嘴、天线、情绪；回传 IMU/ToF/足触/电量） | `udp://127.0.0.1:9200` (`tools/hil_microduck_bridge.py`) |
| **Ch-3** | 桌面机器人 | `microduck_sts_serial` | **Open Duck Mini v2 14 路 Feetech STS3215 串口直驱**（左腿 ID 1–5、右腿 ID 6–10、颈头 ID 11–14） | **Feetech STS3215 1 Mbps Sync-Write (`0x83`)** + 广播力矩急停 (`0xFE`) | `/dev/cu.usbmodem*` |
| **Ch-3** | 桌面机器人 | `reachy_mini_udp` | **Pollen / Hugging Face Reachy Mini**（6-DOF Stewart 头部 + 双天线） | UDP/JSON SDK 网关 | `udp://127.0.0.1:9210` |
| **Ch-3** | 桌面机器人 | `desktop_pet_udp` | **通用桌面伴随/四足机器人（Mini Pupper / DeskPet）** | 统一 `[vx, vy, wz]` + 姿态/动作/情绪 JSON-UDP 协议 | `udp://127.0.0.1:9200` |

```mermaid
flowchart LR
    Voice["Omni 全双工语音<br/>Earlybird-29M EN / Faster-Whisper ZH"] --> Arbiter["意图仲裁与安全急停<br/>(并发不中断机械臂)"]
    UI["3D Studio WebGL2 + 硬件面板<br/>REST /v1/* & WS /ws"] --> Runtime["Kinesis 25Hz Runtime"]
    Arbiter --> Runtime
    Runtime --> Ch1["Ch-1 机械臂 DAL<br/>Franka / SO-100 / UR5e"]
    Runtime --> Ch2["Ch-2 灵巧手 DAL<br/>Inspire RH56 / LEAP 16-DOF / Dex3"]
    Runtime --> Ch3["Ch-3 桌面机器人 DAL<br/>NVIDIA Microduck / Reachy Mini / DeskPet"]
```

---

## 2. 支持的功能范围（控制 × 状态读取 × 指令交互 × 安全联锁）

### 2.1 灵巧手功能范围 (`rua/dexterous_hand.py`)
- **运动与手势控制**：
  - 9 种语义手势一键切换：`open`、`power_grasp`、`pinch`、`tripod`、`point`、`ok`、`peace`、`wave`、`fist`；
  - 底层 6-DOF 连续关节目标 `targets: [pinky, ring, middle, index, thumb_flex, thumb_abd]`（自动映射至 12 耦合关节 / LEAP 16-DOF 弧度 / Inspire `0–1000` 寄存器值）；
  - **末端法兰热挂载（`mounted_on_arm`）与机械臂自动协同**：抓马克杯采用包络抓、抓玻璃杯自动限力精密捏、抓方块/苹果采用三指稳抓；
  - 硬件力控上限护栏（默认 `max_force_norm = 0.80`，易碎品自动降限至 `0.42`）与单步闭合速率限制。
- **状态与传感器读取**：25 Hz 推送 6-DOF 位置、12 关节耦合弧度、5 指指尖接触力 `finger_forces_n` 与总握力 `total_force_n`、当前手势、挂载状态、驱动连接与 UDP RTT 延迟、HIL 电机温度与急停状态。
- **全双工并发指令交互**：中/英文自然语言并发下发（不中断机械臂任务），如 `"灵巧手比个OK"`、`"Hand pinch"`，以及并发只读问答 `"灵巧手现在什么手势？握力多大？"`。

### 2.2 英伟达 Microduck 小黄鸭 & 桌面机器人功能范围 (`rua/desktop_robots.py`)
- **双足步态与全身动作控制**：
  - 连续平面速度指令 `vel: [vx, vy, wz]`（安全限幅 `max_vx=0.22 m/s, max_wz=1.60 rad/s`）与桌面电子围栏（自动规避 Franka 基座碰撞区）；
  - 14 种高层具身动作原语：`walk_forward`、`walk_backward`、`turn_left`、`turn_right`、`spin`、`walk_to`、`home`、`greet`、`dance`、`nod`、`shake_head`、`quack`、`crouch`、`curious`、`look_at`、`stop`；
  - 4-DOF 颈/头姿态 `head: [neck_pitch, head_pitch, head_yaw, head_roll]`、双天线表情、鸭嘴开合 `beak ∈ [0,1]` 与 6 种情绪灯效。
- **机载传感器实时回读**：9-DOF **BNO055 IMU**、**双足触地微动开关**、**8×8 ToF 前向激光测距**、**电池电量与电压**及当前 Isaac Lab ONNX 策略状态。
- **三端全局急停联锁**：语音喊 `"Stop!"` / `"急停"` 或点击 E-STOP 时，`< 20 ms` 内同步冻结**机械臂 + 灵巧手（防跌落保握持）+ Microduck 桌面机器人**三端硬件与仿真。

---

## 3. 现有接口兼容性保障（Zero-Breaking Additive Contract）

| 兼容性维度 | 保障策略 |
| :--- | :--- |
| **默认行为 100% 不变** | 启动默认保持 `sim_franka` 7-DOF 平行夹爪（`dexhand.mounted_on_arm = False`），所有既有机械臂与 99 项官方 MuJoCo Benchmark 逻辑零改动。 |
| **状态帧向后兼容** | `GET /v1/state` 与 WS `state` 帧保留全部既有顶级字段；新设备数据以增量可选键挂载于 `embodiment.dexhand`、`embodiment.desktop_robot`、`hardware.dexhand`、`hardware.desktop_robot`。 |
| **REST 接口增量扩展** | `GET /v1/hardware` 追加 `dexhand` / `desktop_robot` 通道；新增独立端点 `/v1/hardware/dexhand`、`/v1/dexhand/{state,command}`、`/v1/hardware/desktop_robot`、`/v1/desktop_robot/{state,command}`。 |
| **WebSocket 协议向后兼容** | 保留所有既有 WS 消息类型；增量新增 `connect_dexhand`、`dexhand_command`、`connect_desktop_robot`、`desktop_robot_command`。 |
| **独立 HIL 协议桥接** | Franka (`tools/hil_robot_bridge.py` · `:9100`)、Microduck (`tools/hil_microduck_bridge.py` · `:9200`)、DexHand (`tools/hil_dexhand_bridge.py` · `:9205`)。 |
