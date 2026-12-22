# Kinesis 第七阶段 · 统一 Panda 仿真、多物体感知与策略评估

## 使用入口

在仓库根目录运行。MuJoCo 后端需要 MuJoCo、SciPy、NumPy 和 OpenCV。本次使用 MuJoCo 3.3.7。已有轻量环境仍可直接启动，旧回合使用原物理版本。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco
```

打开[任务与迁移](http://127.0.0.1:8790/mission.html)，检查页头显示「MuJoCo · Panda 7 轴」。点击「开始观测」查看顶视候选、桌面上方高度和短时轨迹。点击「启动 MuJoCo 任务」执行巡检蓝块、放入 A、红杯放入 B。若已配置 RealSense，观测优先使用其配准帧。已有「按标记独立预演」需要五个稳定标记，使用另一个同后端实例，运行结束可导出回合。

[桌面截图](../benchmarks/results/phase7/desktop.png)和[手机截图](../benchmarks/results/phase7/mobile.png)的平面标记来自测试夹具，多物体框来自 MuJoCo 顶视相机。两个来源独立。

## 主运行时

- [PandaSim](../rua/panda_sim.py)实现与轻量桌面相同的动作和观测接口。[RUARuntime](../rua/runtime.py)构造时选择一个后端。技能、任务编排、世界状态、独立预演、回合检查器和反事实回放沿用现有入口。后端在会话期间固定。MuJoCo 会话拒绝机械臂驱动连接，检测到外接驱动时阻止控制步。
- 读取仓库 Panda XML 的关节、惯量、夹爪传动和约束。原始 STL 缺失，使用 Studio 顶点生成连杆凸包，指尖使用盒形接触面。杯瓶使用圆柱和内缩平底，苹果用球体。开启重力补偿，调节关节阻尼和夹爪增益。物体为独立自由刚体，双指对同一物体各自检测到法向载荷才记录持有。仿真停机冻结世界。强制滑落是人为注入的扰动。
- 2 ms 物理步长，控制周期余数累计。巡检、抓取、抓放和放置使用测得的 TCP 与目标之间的误差，经原安全过滤器和逆运动学进入关节伺服。其余技能保留原有控制路径。当前验收覆盖巡检和抓放，未验证所有组合技能、碰撞几何或真实机械臂参数。
- [回合记录](../rua/episode.py)增加物理版本 3、关节位置、指间开度和按物体汇总的法向力，回放逐控制步核对。旧版本 1 和 2 继续使用原适配器。精确回放依赖相同模型资产和数值环境。跨平台结果可能有差异。

## 开放词汇与几何跟踪

[感知模块](../rua/instances.py)从配准深度随机采样拟合桌面，分割高出平面约 12–200 mm 的连通区域。颜色不作为固定类别白名单。输出可见表面中心、候选框、估计高度和有足够方向证据的长轴。接触或重叠物体可能合并，圆形或近方形目标的长轴留空。近邻关联使用颜色和三维位移，轨迹最多保留 0.5 秒，匹配歧义时清空位置。相机读取使用主机时间，仿真使用场景时间。

- `GET /v1/vision/instances` 返回只读观测。按需采集后，近期观测也可从 `/v1/world` 的 vision.instances 读取。坐标单位米，光学系为右、下、前。轨迹编号不是场景物体标识。
- 输入 `blue square. red circle. yellow circle. green circle.`，点击「按词查找」。接口使用同一彩色帧和深度帧，将 Grounding-DINO 的候选框与几何框按重叠面积匹配。分数不足 0.30、交并比不足 0.45 或标签冲突时保留 unknown。模型未加载时可继续使用几何检测。语义查询结果为独立快照，不写回实时位姿。
- [视觉复测](../benchmarks/results/phase7/vision.json)共 12 帧、60 个场景物体样本，其中 48 个可见候选匹配到真实物体。苹果被机械臂遮挡，未返回坐标。匹配样本的最大平面误差 5.329 mm。蓝块改成紫色时编号改变，改色后连续 11 帧保持同一轨迹。另一次原色快照使用本机模型，四个候选匹配到四个颜色形状词。结果仅覆盖这个构造场景。
- 任务调度仍使用仿真场景对象。未知实例、开放词汇标签及相机坐标不会自动产生抓取动作。尚未验证真实设备、无桌面环境、通用六自由度估计和长时遮挡后的身份恢复。

## 持续积累与策略比较

[触觉经验库](../rua/tactile.py)仅接收物理版本 3 的完整仿真回合，先重放，再核查接触证据和虚假成功。重复回合 ID 被拒绝。失败和恢复原因保留用于回归选例。仅成功、无恢复、至少五个搬运样本的回合提供力值。每个物体至少需要两个合格回合，载荷离散过大时沿用默认条件。

取各回合搬运段法向力中位数，再取跨回合中位数的 70%，限定于 6–20 N。候选策略同时检查夹爪闭合指令和实际接触力。该阈值仅决定何时进入起提阶段。它不改变夹爪驱动增益。默认控制器使用原闭合进度条件。经验库支持显式增量更新，原文件不覆盖。

```bash
.venv-bench/bin/python -B -m rua.tactile episode.json --base benchmarks/results/phase7/bank.json --out /tmp/kinesis7-next.json
.venv-bench/bin/python -B benchmarks/run_phase7.py /tmp/kinesis7-compare --bank /tmp/kinesis7-next.json
.venv-bench/bin/python -B server.py --physics mujoco --lift-bank /tmp/kinesis7-next.json
```

第一条命令的 episode.json 为新增导出回合。最后一条仅用于显式试用候选。额外回合的训练场景应与评估场景分开，导入工具按 ID 去重，无法自动识别同一场景的不同录制。

[本轮经验库](../benchmarks/results/phase7/bank.json)保留两条正常回合和一条滑落恢复回合。蓝块候选阈值 16.534 N，红杯 17.508 N。学习过程读取到滑落记录后，在不同位置追加滑落对照。[配对报告](../benchmarks/results/phase7/report.json)中每个场景都从相同初始条件分别运行默认和候选控制器。

| 蓝块初始 X | 默认步数 | 候选步数 | 各策略恢复次数 | 任务终态 |
|---|---:|---:|---:|---|
| −115 mm | 388 | 388 | 0 | 均稳定 |
| −35 mm | 383 | 383 | 0 | 均稳定 |
| −85 mm，强制滑落 | 485 | 485 | 1 | 均稳定 |

三个采集回合及六个评估回合均完成，回放未发现虚假成功。抓放后十帧持续达标。巡检结束后机械臂转入下一技能，后十帧仅四帧保持巡检姿态。任务终态按两件物体落区、释放和连续稳定性独立核查。

若候选未稳定、出现虚假成功、恢复次数增加，或载荷峰值或步数增加超过 5%，对照程序拒绝候选。至少两个场景出现改善才会推荐候选。本轮判定 retain，保留原策略。不会自动覆盖运行中配置。本阶段学习范围是起提条件标定和失败选例，没有训练通用策略网络。

## 复现

以下实验和截图命令需使用尚未创建的输出路径。语义测试需要本地缓存的 Grounding-DINO 权重。省略 --ground 可单独测试几何跟踪。浏览器测试需要 Playwright 与 Chrome。

```bash
.venv-bench/bin/python -B -m pytest -q tests
.venv-bench/bin/python -B benchmarks/run_phase7.py /tmp/kinesis7-run
.venv-bench/bin/python -B benchmarks/check_phase7_vision.py /tmp/kinesis7-vision.json --ground
.venv-bench/bin/python -B benchmarks/check_mission_ui.py /tmp/kinesis7-ui --physics mujoco
.venv-bench/bin/python -B benchmarks/check_mission_ui.py /tmp/kinesis7-light --physics tabletop
```

[第七阶段测试](../tests/test_phase7.py)还覆盖相机掉帧、遮挡、歧义、重复证据、候选回退、停机、复位、接触记录篡改与浏览器整数格式。工作台端到端测试覆盖 386 步 MuJoCo 独立预演、下载、回放、在线任务启动与取消，以及 390 px 宽度布局。
