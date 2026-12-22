# Kinesis 第十阶段 · 物体动力学、风险 MPC 与多视角回放

## 工作台与接口

使用第九阶段末端运动校准参数和本阶段物体动力学参数。工作台不会自动切换控制器。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json \
  --object-world benchmarks/results/phase10/calibrated/world.json
```

进入[任务与迁移](http://127.0.0.1:8790/mission.html)，选择「四物块跟踪」，场景 876，点击「读取场景」，点选最左物块，选择「物体风险 MPC」与「接近中移位 18 mm」。也可选择「主相机单帧丢失」，检查第 7 步的侧视补充。主相机初始不可用时不启动。所有动作只在独立 MuJoCo 实例执行。

[桌面工作台](../benchmarks/results/phase10/calibrated/ui/pick.png) · [窄屏](../benchmarks/results/phase10/calibrated/ui/mobile.png) · [三维回放](../benchmarks/results/phase10/calibrated/ui/review.png) · [下载示例](../benchmarks/results/phase10/calibrated/ui/visual.json)

`POST /v1/vision/pick` 先提交 `{"action":"preview","seed":876,"clutter":true}`，确认 `risk_ready` 后提交 `{"action":"run","seed":876,"selection":0,"clutter":true,"mode":"risk","fault":"late_shift"}`。权重路径只由启动参数配置。风险模式要求四物块与两个检查点同时就绪。第八、九阶段模式保持可用。

[回合检查器](http://127.0.0.1:8790/inspector.html)沿用版本 5 物理记录。绿色短线是末端预测，半透明蓝球是第五步四个物体的预测中心和估计半径，单位为米。每步的 `world.prediction.objects` 按预测步、初始轨迹编号、[x,y,z,r] 排列。`risk` 记录原候选选择、风险代价、阻断数量及实际指令是否改变。物理复核重建主视与侧视检测、相机选择、融合、轨迹与最终放置。预测数组供诊断，回放不重跑优化器。

## 模型与决策

1. [物体模型](../rua/object_world.py)为每个物体维护中心、速度、半宽和半高。以 40 ms 为一步，由重力、滑动减速和相对位置得到初始运动估计。按预测接近程度构造邻物交互特征，采用对物体顺序不敏感的求和聚合。按静止、滑动、空中运动和可能交互分组。静止物体保持当前位置，避免翻倒后按原高度错误抬升。其他组训练四个泊松重采样的岭回归残差模型。
2. 训练使用仿真位置和速度作为监督。运行时使用 RGB-D 轨迹及差分速度更新物体状态，夹持时结合末端反馈和接近前确认的偏移，释放后回到自由运动。夹持期间采用刚性跟随近似，接触丢失仍由触觉联锁处理。评估真值在执行后独立记录，不反馈给控制器。
3. 模型成员的分歧与各运动组的校准残差共同给出一步半径。用校准场景内不跨重置的五步窗口估计各步误差与累积半径的比例，按第 90 百分位放大半径。视觉陈旧度及夹持时的附加误差采用启发式估计。覆盖率是对物体样本的边际统计，不保证整条轨迹、碰撞概率或每个场景都达到 90%。
4. [风险 MPC](../rua/horizon.py)保留七条候选，在持物时另允许一条限制运动变化的候选。每步预测四个物体，将邻物与目标的估计半径加入间隙约束，剔除预测侵入的候选。对小间隙、低夹持力下的突然加减速增加代价，全部不可行时停止。每次只执行第一步。限制只覆盖近似几何和末端负载，不包含全臂碰撞保证。
5. [主动观测](../rua/active_views.py)在主相机漏检或顶面支持不足时，按预估手部遮挡、视场和目标优先级，从横向相距主相机 ±140 mm 的两台平行虚拟相机中选一台。通过已知外参对齐，拒绝重复匹配与明显冲突，保留清楚的主视检测。补回次数按物体和帧计数。两侧视角都无法消除的遮挡仍可能导致退让或中止。

## 经验库和复现

[采集器](../benchmarks/collect_phase10.py)对两对物块施加随机初速度或设置释放高度，每段独立仿真 10 步。每步保存四个物体的联合状态和下一步位置。80 个场景种子，每个 60 段，共 4,800 段、48,000 个联合时间步、192,000 条物体转移。相同场景的片段始终归到同一分区。按种子末位划分，0 到 7 训练，8 校准，9 测试。对应物体转移数为 153,600、19,200 和 19,200。

[经验库](../rua/object_replay.py)按种子追加只读分片，拒绝覆盖同名分片。内存映射分批重放，分运动组累积充分统计量，每组和每个预测步的分位数样本上限为 65,536。增加新分片后可重新流式拟合全部历史数据。训练不依赖图像文件。当前经验库覆盖自由运动和初速驱动的物体交互，未学习全套机械臂接触动力学。

[可重放数据包](../benchmarks/results/phase10/transitions.zip) · [训练脚本](../benchmarks/train_phase10.py) · [模型](../benchmarks/results/phase10/calibrated/world.json) · [分区与测试指标](../benchmarks/results/phase10/calibrated/report.json)

以下命令使用新目录。第一步可替换为 `.venv-bench/bin/python -B benchmarks/collect_phase10.py "$D/store" --start 320000 --shards 80` 重新生成物理样本。使用已归档数据在本机重训，参数与指标均逐字节一致。

```bash
D=$(mktemp -d)
unzip -q benchmarks/results/phase10/transitions.zip -d "$D/store"
.venv-bench/bin/python -B benchmarks/train_phase10.py "$D/store" "$D/model"
cmp "$D/model/world.json" benchmarks/results/phase10/calibrated/world.json
.venv-bench/bin/python -B benchmarks/audit_phase10.py "$D/store" "$D/model/world.json" "$D/horizon.json"
.venv-bench/bin/python -B benchmarks/collect_phase10.py "$D/confirm" --start 330009 --test-only --shards 8
.venv-bench/bin/python -B benchmarks/audit_phase10.py "$D/confirm" "$D/model/world.json" "$D/confirmation.json"
.venv-bench/bin/python -B benchmarks/run_phase10.py "$D/paired.json" --start 440000 --workers 7
.venv-bench/bin/python -B benchmarks/summarize_phase10.py "$D/paired.json" "$D/summary.json"
.venv-bench/bin/python -B benchmarks/run_phase10.py "$D/controls.json" --faults --workers 2
.venv-bench/bin/python -B benchmarks/check_phase8_ui.py "$D/ui" --risk
.venv-bench/bin/python -B -m pytest -q tests
```

## 预测验证

[一步测试](../benchmarks/results/phase10/calibrated/report.json)在 19,200 条物体转移上测得位置 RMSE 3.513 mm。保持静止为 11.815 mm，匀速外推为 6.268 mm。按模型判定的滑动、空中运动和交互组分别为 5.027、3.951 和 4.735 mm。静止组为 0.646 mm，略高于匀速基线的 0.634 mm。交互组依据几何接近程度划分，不能当作真实碰撞标签。

[原始五步评估](../benchmarks/results/phase10/horizon.json)中仅按平方和开方合成半径，第五步覆盖率为 75.99%。[逐步校准后](../benchmarks/results/phase10/calibrated/horizon.json)同一测试集为 89.74%。另用全新种子生成 19,200 条转移作[独立复核](../benchmarks/results/phase10/calibrated/confirmation.json)，每步各有 3,840 个预测，窗口内不读取中间真值。

| 独立复核 | 模型 RMSE | 静止基线 | 匀速基线 | 半径覆盖率 |
|---|---:|---:|---:|---:|
| 40 ms | 3.39 mm | 15.31 mm | 8.16 mm | 92.40% |
| 120 ms | 12.66 mm | 34.86 mm | 44.84 mm | 89.22% |
| 200 ms | 17.48 mm | 45.61 mm | 86.16 mm | 89.87% |

## 闭环控制验证

[配对实验](../benchmarks/results/phase10/calibrated/paired.json)按种子 440000 到 440015、目标序号与扰动配对。无扰动、起始移位、接近中移位和主相机单帧丢失各四组。三种策略共执行 48 次。[指标汇总](../benchmarks/results/phase10/calibrated/summary.json)使用全部 16 组计算成功次数，仅对三者都完成且物理落稳的 15 组比较动作、落点与加速度，避免提前中止拉低步数。

| 方法 | 完成 | 平均步数 | 平均落点误差 | 各回合夹持期末端峰值加速度均值 |
|---|---:|---:|---:|---:|
| 第九阶段 MPC | 15/16 | 208.53 | 1.969 mm | 6.371 m/s² |
| 单相机风险 MPC | 15/16 | 209.07 | 2.081 mm | 6.259 m/s² |
| 多视角风险 MPC | 16/16 | 198.73 | 2.080 mm | 6.259 m/s² |

两种单相机方案均在 440009 的主相机丢帧后失去目标并停止。多视角方案在该场景用 192 步完成任务。没有误报成功。与单相机风险 MPC 对比，侧视补偿对步数的影响大于对加速度的影响。与第九阶段基线对比，平均落点误差增加约 0.11 mm，峰值加速度均值下降约 1.75%。这组小样本尚不能证明真实碰撞率或滑落率下降。峰值加速度根据 40 ms 末端位置变化差分估计。

多视角组共读取 324 帧侧视图，补回 62 个物体检测。相对同一状态下的原七候选评分，风险控制改变 85 步动作。12,692 次物体一步预测的三维位置 RMSE 为 2.20 mm。夹持目标的 1,412 次一步预测为 2.19 mm，估计范围覆盖 97.88%。单场景 440006 的夹持覆盖率仅 76.25%，侧视引起的定位偏差仍值得跟踪。夹持和自由运动的误差分布不同。

[七个控制与异常回合](../benchmarks/results/phase10/calibrated/controls.json)均通过物理与视觉回放。接近中移位与主相机单帧缺失完成任务。初始缺图、超限移位、邻物移动、滑落和末端失明均未被确认成功。滑落是外部强制扰动，控制器在触觉丢失后中止，模型没有提前预知该事件。Chrome 在场景 876 下验证了抓放、下载、390 像素布局、导入及 38 帧证据复核。

最终复现依据为本目录链接的 `calibrated/` 结果。其余同级结果保留作开发过程对照，包括早期静止高度偏差、夹持定位偏差与多步覆盖率偏低的试验。控制器仍假设已标定、固定朝向的相机、已知桌面高度、四个可按外观区分的方形物块与已知放置区。未覆盖任意物体数量、同色堆叠、真实传感器噪声或实体机器人。
