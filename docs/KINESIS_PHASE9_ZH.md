# Kinesis 第九阶段 · 多步 MPC、四物块跟踪与经验复用

## 工作台

从仓库根目录启动，显式选择第二轮经验库。省略库时五步 MPC 不可用。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco --transition-bank benchmarks/results/phase9/next/bank.json
```

在[任务与迁移](http://127.0.0.1:8790/mission.html)的「视觉自主抓放」选择「四物块跟踪」，场景填 876。读取后点选最左物块，选择「五步 MPC」和「接近中移位 18 mm」，执行抓放。结果可下载并导入[回合检查器](http://127.0.0.1:8790/inspector.html)。三维视图中绿色短线是当前决策的五步预测，黄色轨迹连接各时刻的一步预测。拖动时间轴检查重新观测和搬运过程。

[工作台](../benchmarks/results/phase9/ui/pick.png) · [窄屏](../benchmarks/results/phase9/ui/mobile.png) · [回放截图](../benchmarks/results/phase9/ui/review.png) · [示例回合](../benchmarks/results/phase9/ui/visual.json)

接口仍是 `POST /v1/vision/pick`。先提交 `{"action":"preview","seed":876,"clutter":true}`，再提交 `{"action":"run","seed":876,"clutter":true,"mode":"mpc","selection":0,"fault":"late_shift"}`。编号取自初始画面的从左到右顺序。双物块默认沿用版本 4，四物块使用版本 5。控制只进入独立 MuJoCo 实例，未连接实体设备。

## 决策与观测

- [预测器](../rua/horizon.py)以实测末端位置、速度、夹持状态为起点。每条候选使用一组反馈增益与阻尼，逐步重算动作、JEPA 位移与学习残差，用预测位移更新位置和下步速度。七条候选各推演五步，覆盖 200 ms 仿真时间。每 40 ms 只执行获选序列的第一个动作，再根据新测量重算。这里的时间均为仿真步长，未承诺实际计算延迟。
- 综合逐步目标距离、末端速度变化、动作幅度、末端与负载对邻物的近似间隙及终点误差。空载和持物指令分别限于 17 和 14 mm。四物块模式使用最近关联的邻物位置，预测侵入间隙或模型输出异常时排除候选，全部不可用时终止。它假定短期内夹持状态不变、邻物静止，尚未模拟未来碰撞后的物体运动，也没有全臂几何避碰保证。
- [场景](../rua/visual_scene.py)有两对相邻物块，颜色互异，横向中心在四个区间内变化，高度、宽度、质量和纵向位置随机。[跟踪器](../rua/table_tracks.py)沿用初次观测建立的编号，按外观、高度、顶面支持像素、外框和位置做双向唯一关联。遮挡时保存最后一次可见位置与观测年龄，搬运期借助末端位置关联，释放后在落点附近重新关联。每 8 个控制步采样，关键动作追加观测。恢复次数统计所有物块，不能等同于目标重定位次数。
- 部分遮挡可能保留完整外框，却令顶面中值偏移超过 12 mm。跟踪要求顶面像素数至少为初始的 78%，邻物偏移需连续两次观测确认。[抓放流程](../rua/visual_pick.py)在接近时发现移位或遮挡，按观测年龄、目标优先级、投影遮挡与移动距离对三个退让位置评分。机械臂主动让出相机视野后复查，最多重试一次。相机本身固定。最后三帧都要确认目标落位且三个邻物均未超限。
- [物理复核](../rua/episode.py)重新执行控制指令，检查仿真状态、RGB-D 检测、跟踪记录、落位及邻物。候选代价与预测路径供诊断用，复核不重新求解 MPC。

## 训练与验证

[批量流程](../benchmarks/run_phase9.py)从第八阶段 64 个场景的冻结库开始，按每批最多 6 个场景采集。以目标序号和扰动组成 12 种训练条件，历史失败、第五步误差和采样不足都会提高下一批优先级。训练只更新岭回归残差统计量，JEPA 主干保持冻结。每轮保存独立目录，包含训练历史、种子、评估集和参数。第九阶段账本拒绝复用已有训练或评估种子，保留首轮评估集专用于旧任务复测。第八阶段的评估种子未导入账本，本轮另选不相交区间。

准入要求候选全部成功并经物理落位确认。相对本轮更新前的 MPC，平均步数增幅须不超过 5%，平均落点误差增量不超过 0.5 mm，第五步误差增幅不超过 2%。新场景和旧任务分别判断。通过只表示允许人工选用。仅用通过的版本作为后续训练起点，工作台不会自动升级。

| 实验 | 累计转移 | 新场景单步落点误差 | 新场景 MPC 落点误差 | 更新前后第五步误差 |
|---|---:|---:|---:|---:|
| [首轮](../benchmarks/results/phase9/first/report.json) | 14,438 | 2.045 mm | 1.664 mm | 2.9811 → 2.9788 mm |
| [续训](../benchmarks/results/phase9/next/report.json) | 16,889 | 2.088 mm | 1.835 mm | 3.0114 → 3.0085 mm |

两轮各 12 个训练场景、12 个全新评估场景。每个新场景使用相同初始条件比较校准单步、更新前 MPC、更新后 MPC。第二轮另用更新前后两个版本复测首轮 12 个场景。共 24 次训练、96 次评估，评估全部成功且无误报。对比同一参数下的单步和 MPC，24 对中 23 对落点误差减小，总体平均从 2.067 降到 1.750 mm，平均控制步数从 201.42 变为 201.58。校准增量在两轮中都没有进一步改变平均落点误差。旧任务第五步误差从 2.9788 降到 2.9764 mm。

预测误差取各回合不重叠五步窗口，排除夹持状态变化的窗口，从窗口初值按已执行动作开环预测，逐预测步计算三维位置 RMSE 后在回合间取平均。该指标衡量已执行动作下的模型误差。实际控制过程中后四步会重新规划。短期复测未发现退化，两个回合批次不足以证明长期抗遗忘。

[训练账本](../benchmarks/results/phase9/next/ledger.json) · [候选库](../benchmarks/results/phase9/next/bank.json) · [异常与遮挡复测](../benchmarks/results/phase9/faults.json) · [自动化测试](../tests/test_phase9.py)

异常复测含两个部分遮挡场景、一个接近途中移位场景，均执行成功。邻物移动、初始失明、超限移位、滑落和验收画面缺失均终止或拒绝确认。其中验收画面缺失时物块实际已落稳。所有八个回合通过回放核对。

## 复现

使用尚未创建的输出目录。浏览器验证需要 Chrome 与 Playwright，四物块模式读取仓库中的第二轮候选库。

```bash
.venv-bench/bin/python -B -m pytest -q tests
.venv-bench/bin/python -B benchmarks/run_phase9.py /tmp/k9-first --size 12
.venv-bench/bin/python -B benchmarks/run_phase9.py /tmp/k9-next --previous /tmp/k9-first --start 220000 --size 12
.venv-bench/bin/python -B benchmarks/check_phase9_faults.py /tmp/k9-faults.json
.venv-bench/bin/python -B benchmarks/check_phase8_ui.py /tmp/k9-ui --clutter
.venv-bench/bin/python -B benchmarks/check_phase8_ui.py /tmp/k9-legacy
```
