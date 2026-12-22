# Kinesis 第十一阶段 · 接触感知的交互式世界模型

## 运行入口

保留原有模式，手动加载三个检查点以启用六物块接触感知实验。只有独立 MuJoCo 会话能执行该控制器，不发送实体机器人指令。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json \
  --object-world benchmarks/results/phase10/calibrated/world.json \
  --contact-world benchmarks/results/phase11/fit/contact.json
```

在[任务与迁移](http://127.0.0.1:8790/mission.html)选择「六物块交错」，输入 530000 并读取场景。无文字提示时系统按邻物间隙与搬运距离推荐可见物块，可手动更换。点选最左物块，切换至「接触感知 MPC」，选择「接近中移位 18 mm」。如需复现低位重抓，重新读取同一场景，点选最左物块并选择「起提时夹爪短暂松开」。

[工作台截图](../benchmarks/results/phase11/ui/pick.png) · [窄屏](../benchmarks/results/phase11/ui/mobile.png) · [三维回放](../benchmarks/results/phase11/ui/review.png) · [完整示例回合](../benchmarks/results/phase11/ui/visual.json)

调用 `POST /v1/vision/pick`，先提交 `{"action":"preview","dense":true,"seed":530000}`。确认 `contact_ready` 后提交 `{"action":"run","dense":true,"seed":530000,"selection":0,"mode":"contact","fault":"late_shift"}`。初始目标编号按横坐标升序排列。可将扰动换成 `early_open` 或省略。权重路径由服务端配置，前端无法指定任意轨迹或设备。

## 控制与数据

- [六物块场景](../rua/visual_scene.py)使用两组三物块交错布局，六个颜色彼此可区分。质量在 0.15 至 0.54 kg 间均匀采样，物体摩擦参数在 0.34 至 0.85 间采样，指垫摩擦参数固定为 0.3。控制器只获得视觉、末端状态、开度和触觉。场景种子、质量、摩擦参数和真实物体编号不进入模型输入。
- [物理适配器](../rua/panda_sim.py)汇总两侧指垫和物块之间的接触。每侧记录法向力之和与各接触点切向力模长之和。单位为 N，读数取每个 40 ms 控制步的采样时刻。接触点的切向合力方向、瞬时冲击峰值及力矩未进入模型。
- [接触模型](../rua/contact_world.py)使用两侧力、开度、末端竖直速度和拟执行的竖直动作，拟合下一步物块与工具的相对高度变化及总法向力。仅在起提阶段使用。相对位移限制在 ±5 mm，法向力预测限制在 0 至 60 N。[五步控制器](../rua/horizon.py)在当前第一步修正物体预测，对下滑和低支撑力增加代价。后续预测步继续沿用刚性夹持近似，下一控制周期用实测值重算。未训练完整三维旋转、推挤或堆叠动力学。
- [多物体预测](../rua/object_world.py)按轨迹数量计算交互项。自由运动部分继续使用第十阶段四物块参数，对六物块的逐体项和成对交互求和。原先的四物块覆盖率不能直接套用到六物块。
- [抓放流程](../rua/visual_pick.py)从初始视图筛选邻物边缘间隙大于 35 mm 的推荐对象，通过周期观测与侧视复核追踪全部物体。最终三帧要求目标稳定且其余五个物块均保持在初始位置 12 mm 内。检测到邻物移动、遮挡无法消除或预测轨迹不满足约束时停止。
- [版本 6 回放](../rua/episode.py)核对控制指令执行后的物理状态、动作前的两侧指垫读数、多视角观测和落位证据。检查器展示实测指垫法向力、下一步预测力与相对位移。先前版本继续使用原场景。预测值及历史决策只用于诊断，物理回放不重新训练或求解策略。

## 从失败中选择动作

[采集器](../benchmarks/collect_phase11.py)在相同初始条件下分别执行每步 14 mm 与 7 mm 上限的起提干预。采集采用直接位置伺服，工作台采用滚动优化，两者动作分布有差异。离线评分要求仍双侧夹持选定物体且其中心高度超过 160 mm。以种子 510000 至 510143 的 144 对记录训练，余下 48 对单独测试。

[训练流程](../benchmarks/train_phase11.py)拒绝重复种子、干预不匹配或起提前触觉状态不同的配对。训练中常速失败 21 次，低速失败 9 次，其中 19 对仅常速失败，7 对仅低速失败，2 对均失败。按起提前触觉和开度检索 24 条近邻。采用距离加权及平滑估计两种动作的失败率，最近样本距离小于 1 且低速估计优势超过 4 个百分点才切换低速。该阈值是本轮实验选择，估计值未作现场校准。

低位失去夹持后，仅当末端不高于起提起点 18 mm 以上、无碰撞警报、已执行不超过 130 步且近邻中有原动作失败而替代动作成功的配对，才允许一次重抓。张开夹爪、退回、重新检查两帧目标与全部邻物，再次接近复查后换用另一上限。第二次失败、较高位置滑落或证据不足均停止。不会把测试失败自动写进训练集。

[配对数据包](../benchmarks/results/phase11/lifts.jsonl.gz) · [接触参数及近邻记录](../benchmarks/results/phase11/fit/contact.json) · [独立起提报告](../benchmarks/results/phase11/fit/report.json)

独立测试共 2,227 个起提控制步。相对高度变化 RMSE 从刚性跟随的 0.521 mm 降至 0.372 mm，总法向力 RMSE 从保持上次测量的 0.916 N 降至 0.802 N。两个动作的失败风险 Brier 分数由训练集固定失败率的 0.0621 降至 0.0610，改善较小。常速、低速与检索策略均完成 45/48 次，未显示单独起提成功率收益。

## 六物块闭环验证

[首轮对照](../benchmarks/results/phase11/paired.json)和[独立复核](../benchmarks/results/phase11/confirmation.json)共 42 对。每对使用相同布局、目标及扰动。基线使用第十阶段风险 MPC 在同一六物块环境运行。新控制器额外启用接触预测、起提限幅选择和低位恢复。首轮使用重抓分支加入前的版本，随后[复跑其四个失败案例](../benchmarks/results/phase11/recheck.json)，结果与旧记录一致。独立复核使用最终控制器。

| 分组 | 基线完成 | 接触策略完成 | 共同完成时的平均步数 | 共同完成时的平均落点误差 |
|---|---:|---:|---:|---:|
| 首轮 24 对 | 19 | 20 | 196.2 → 210.0 | 2.875 → 2.047 mm |
| 独立复核 18 对 | 17 | 17 | 193.2 → 209.2 | 2.596 → 2.436 mm |

没有误报成功。独立复核中，540001 在低位重抓后完成，540012 在再次失去夹持后停止。独立复核 513 个可评分起提步的相对位移误差从 0.389 mm 降至 0.306 mm，法向力误差从 0.515 N 降至 0.499 N。此处比较实际物体相对末端的竖直变化与预报值，只统计有前后采样的起提步。

[短暂开爪干预](../benchmarks/results/phase11/recovery.json)单独复用首轮前六个布局。在起提开始时覆盖至多四个夹爪指令，直至失去夹持或达到上限。基线完成 0/6，新策略在 530000、530001 和 530003 中找到替代动作证据并完成重抓，另外三次停止。该干预未提前告知预测器，法向力 RMSE 为 3.884 N，比保持上次测量的 2.233 N 更差。恢复依赖真实触觉反馈和重新观测，不能解释为提前预测了意外开爪。

[七个受控回合](../benchmarks/results/phase11/controls.json)全部完成物理复核。接近移位与主相机单帧丢失均完成放置。初始缺图、过大移位导致目标歧义、邻物移动、高处强制滑落及验收缺图均未报告成功。Chrome 完成 530000 的点选、抓放、下载、窄屏检查和 39 帧回放验证。

[准入脚本](../benchmarks/summarize_phase11.py)按种子、目标和扰动配对。候选误报或丢失任一基线成功案例时拒绝。要求两轮成功数分别增加，且共同完成时平均步数增幅不超过 10%，峰值力均值增幅不超过 5%，落点误差均值增量不超过 0.5 mm。强制开爪单项不能使策略升级。[本轮结论](../benchmarks/results/phase11/summary.json)为保留原策略。新模式仅供显式选择。此规则是本轮仿真实验的工程判据，未验证真实设备安全性。

## 复现命令

在项目根目录执行。接触采集与完整闭环实验相互独立，闭环脚本读取仓库中的冻结参数。若要重新采集，将下方训练命令的输入替换为第一步生成的压缩文件。

```bash
D=$(mktemp -d)
.venv-bench/bin/python -B benchmarks/collect_phase11.py "$D/lifts.jsonl" --count 192 --workers 7
gzip -c "$D/lifts.jsonl" > "$D/lifts.jsonl.gz"
.venv-bench/bin/python -B benchmarks/train_phase11.py benchmarks/results/phase11/lifts.jsonl.gz "$D/fit"
cmp "$D/fit/contact.json" benchmarks/results/phase11/fit/contact.json
.venv-bench/bin/python -B benchmarks/run_phase11.py "$D/paired.json" --workers 7
.venv-bench/bin/python -B benchmarks/run_phase11.py "$D/confirmation.json" --start 540000 --count 18
.venv-bench/bin/python -B benchmarks/run_phase11.py "$D/controls.json" --start 530000 --controls --workers 3
.venv-bench/bin/python -B benchmarks/run_phase11.py "$D/recovery.json" --start 530000 --count 6 --workers 5 --recovery
.venv-bench/bin/python -B benchmarks/summarize_phase11.py "$D"
.venv-bench/bin/python -B benchmarks/check_phase8_ui.py "$D/ui" --contact --seed 530000
.venv-bench/bin/python -B -m pytest -q tests
```

[自动化测试](../tests/test_phase11.py)覆盖指垫读数篡改、动作条件预测、替代动作证据、缺失模型与不完整观测。尚未验证同色堆叠、真实指垫噪声、非方形物体及实机闭环抓放。
