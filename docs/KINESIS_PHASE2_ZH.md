# Kinesis 第二阶段 · 从控制步到失败复盘

## 五分钟复现

在项目根目录启动已配置好依赖的 RUA 工作台。

```sh
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790
```

1. 打开[示例回合](http://127.0.0.1:8790/inspector.html?example)。也可以从工作台顶部进入「回合检查器」，再点「载入示例」。检查器在新标签页打开，播放和暂停只控制回放。工作台继续运行。
2. 点击「下一处异常」定位第 99 步。红杯右推的接近点进入 Microduck 避障区，控制器在扫动前报告 `PUSH_APPROACH_BLOCKED`。选中第 86 步可查看蓝块通过验证时的证据。
3. 点击「复核原回合」。两个终止事件都有完整的后续 10 步观测，其中蓝块持续达标，红杯受阻。只有蓝块被声明成功，所以误报为 0/1。
4. 选择蓝块，在第 35 步将它移到 (0.16, 0.04) 米。点击「对比扰动结果」，紫色轨迹显示扰动后的物体位置。原命令错过蓝块，持续成功从 1/2 降到 0/2。这只说明固定命令对该扰动敏感。评估重规划能力需要另跑闭环场景。
5. 复盘自己的回合时，在纯仿真工作台重置后执行任务，结束后等待至少 10 步，再读取工作台快照并保存 JSON。重置会清空旧记录。打开本地文件时由浏览器解析，点击复核或对比会把回合发送到当前 Kinesis 服务。

## 三个模块如何协作

### Unified World State

[WorldState](../rua/world.py) 在控制前采样，控制后记录下一帧。[运行时](../rua/runtime.py) 把机械臂估计、桌面物体、场景、灵巧手、桌面机器人、四足机器人、视觉配对元数据和模型预测放进分离的字段。规划与问答读取带硬件估计的机械臂观测。各设备读数依次采集，不能据此推断传感器硬同步。

- `GET /v1/world` 返回当前快照。WebSocket 和 `GET /v1/state` 保留 `embodiment`，并用同次采样的 `world` 补充来源、预测及时间。位置按米计，时间按秒计，`captured_at` 来自本进程单调时钟。
- `episode_id` 随重置改变，`sequence` 跨回合递增。回合内 `tick` 从 0 开始。验证事件基于本步命令发出前的观测，轨迹点显示该步执行后的状态。核对临界帧时请查看事件内的 `sample`。
- `sources.arm` 可为真实反馈，物体、夹持关系、分区和障碍仍来自仿真。视觉配对来源不符或序号超前时标记过期。工作台的视觉检测没有被提升为真实物体位姿。
- 仿真中 [JEPA](../rua/jepa.py) 在动作执行和模型更新前预测下一步末端 XYZ。时间轴展示预测与观测的三维欧氏距离，单位为毫米。地图是 XY 投影。旧日志或缺失预测的帧显示空值。预测不回填观测。

### Modular Skill Engine

[注册表](../rua/skills/__init__.py) 为每个智能体分别创建 14 个机械臂处理器和 6 个即时处理器，数量包含内部技能。可通过 `GET /v1/skills` 分别查看对外规划说明 `skills` 和运行时目录 `execution`。

- [引擎](../rua/skills/engine.py) 管理步进、连续达标、证据不足等待、恢复及可选伺服命令。运动、抓放、推动和即时设备操作按文件拆分。抓放族共用状态机。处理器仍使用智能体的感知和记忆服务。
- [智能体](../rua/agent.py) 保留程序编译、调度、抢占、停止和最终安全过滤。每次执行用 `skill_id` 关联阶段与验证。无效状态终止执行，无效判定进入 UNKNOWN。
- 新增技能时，在对应文件实现处理器，在本地注册，按需补充规划参数和编译规则。将可复现的完成条件写入[共享验证器](../rua/verification.py)，并补测缺失证据、失败恢复、停止和回放。自定义 Python 判定函数无法通过 JSON 传给回放端。

### Episode & Failure Inspector

[回合日志](../rua/episode.py) 使用 schema 1，新增字段可选，保留第一阶段样本兼容性。每步保存控制命令、物体与末端位置、技能目标、来源、设备摘要及预测。检查器支持逐帧、变速、异常跳转和证据展开。当前实现覆盖桌面轨迹和机械臂验证，未重建完整三维场景或相机画面。

`GET /v1/episode` 导出当前回合。`POST /v1/episode/replay` 接收 `episode` 对象和可选的 `disturbance`，后者示例如下。

```json
{"tick":35,"obj_id":"blue_cube","x":0.16,"y":0.04}
```

服务用新建的桌面模拟器核对序号、命令、状态和判定，再用另一个模拟器生成一次物体移动分支。回放不访问控制驱动。最多 8192 个事件，请求体上限 32 MB。记录截断、包含硬件来源或基线不一致时拒绝仿真复核。复核并发冲突返回 409。复核只检查记录的内部一致性，不能证明日志来源真实。

## 回归流程

在项目根目录执行以下命令。输出路径请使用新目录或新文件。

```sh
export HF_HUB_OFFLINE=1
.venv-bench/bin/python -B -m pytest -q tests
.venv-bench/bin/python -B benchmarks/run_phase2.py
.venv-bench/bin/python -B benchmarks/run_phase1.py --output /tmp/kinesis-push-matrix
.venv-bench/bin/python -B benchmarks/run_rua_agent_bench.py phase2 /tmp/kinesis-rua.json
node --input-type=module --check < web/inspector.js
```

[第二阶段脚本](../benchmarks/run_phase2.py) 从运行时重新生成示例并检查两条轨迹，附加 `--save 路径.json` 可保存新样本。[跨模块测试](../tests/test_phase2.py) 还覆盖快照隔离、混合来源、无效判定、旧文件、损坏记录、回放并发与驱动隔离。示例文件内的时间和执行 ID 每次生成都会变化。

本轮用本地仿真与模拟反馈验证，未连接实体设备，也未运行远端多模态模型或封存的 LIBERO 实验。

## 本轮验证记录

| 检查 | 结果 |
|---|---|
| 离线测试 | 192 项通过，另有 96 个子测试通过 |
| [RUA 基准](../benchmarks/results/phase2/rua.json) | 18/18，通过指代、设备、验证、恢复、安全与记忆场景 |
| [推动矩阵](../benchmarks/results/phase2/push.json) | 19/19 符合预期，无遮挡持续成功 18/18，受阻场景正确终止 |
| 重构前后对照 | 蓝块右推、红杯受阻、红杯放入 B 区、受扰蓝块放入托盘和心形轨迹共五组，逐步命令、阶段、技能名与桌面状态一致 |
| [浏览器复盘](../benchmarks/results/phase2/inspector.png) | 无头 Chrome 验证示例失败定位、扰动对比、旧 JSON 复核、快照与导出。390 像素视口无页面横向溢出 |
