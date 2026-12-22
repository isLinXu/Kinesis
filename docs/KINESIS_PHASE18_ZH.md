# Kinesis 第十八阶段 · 多任务示范、全程控制与异形抓取

## 工作台

从项目根目录运行以下命令。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco
```

打开[工作台](http://127.0.0.1:8790/mission.html)，选择「多任务 · 异形抓取」。输入场景 192016 和“麻烦把红色的那根挪到右边，谢谢”，读取场景后选择移动障碍物。另可试“检查红色物体”和“把蓝色放到左近区”。检查任务要求抓起目标并放回原处，验收不包含缺陷检测。每条指令处理一个物体。

[桌面](../benchmarks/results/phase18/ui/pick.png) · [窄屏](../benchmarks/results/phase18/ui/mobile.png) · [三维回放](../benchmarks/results/phase18/ui/review.png) · [可导入回合](../benchmarks/results/phase18/ui/visual.json)

沿用 `POST /v1/vision/pick`。action 支持 preview 和 run，fault 可为 null、obstacle 或 blind。

```json
{"action":"run","seed":192016,"multitask":true,"prompt":"请把红色物体放到右区","fault":"obstacle"}
```

所有控制命令仅发送到新建的 MuJoCo Panda 仿真。没有接入真实相机或机器人。该模式运行本地小型分阶段策略，不需要加载 Qwen。上一阶段的 Qwen3-VL 工作台仍可独立使用。

## 数据与学习

[数据生成器](../benchmarks/dataset18.py)将运动学教师轨迹按 256 条一组写到 36 个 NPZ 分片。[清单](../benchmarks/results/phase18/corpus/manifest.json)记录来源、生成种子、列名、尺度和样本数。每个场景提供中英文指令之一、两个候选物体的颜色、三维抓取点、选中目标、落区任务、抬高绕行标志及十阶段教师目标。每步包含局部回合编号、阶段、执行前末端位置、三轴位移、夹爪指令和阶段结束标记。位置与位移为整数，单位 10 微米。训练源是程序生成的运动学轨迹，未将其计作真实图像、MuJoCo 接触示范或人工遥操作。

| 分组 | 回合数 | 步数 | 种子起点 |
|---|---:|---:|---:|
| 训练 | 8,192 | 1,443,553 | 180000 |
| 验证 | 512 | 90,770 | 190000 |
| 测试 | 512 | 90,150 | 191000 |
| 合计 | 9,216 | 1,624,473 | |

[训练程序](../benchmarks/train_phase18.py)逐片读取数据，禁用 pickle，拒绝跨分组种子重叠、异常动作、缺失阶段和不完整回合。只在训练分片拟合参数。[策略文件](../benchmarks/results/phase18/actor.json)保留各阶段的目标映射、速度增益、夹爪动作、持续时间、颜色匹配矩阵和语言权重。验证、测试各 512 条均正确选择任务和目标。测试集平移向量均方根误差约 0.0046 mm，与教师动作量化精度同量级。分组共用生成机制，这个指标只衡量对教师的拟合。

[运行策略](../rua/multitask.py)用颜色词与视觉区域匹配，以左右、远近与检查词特征预测任务，再将视觉估计的抓取点、障碍状态和阶段送入回归模型。接近、下降、闭合、起提、运输、放置、释放、撤离、清空视野和静置均使用学习出的动作参数。位置和夹爪按仿真步更新。视觉目标由初始三视图获得，接近时复测，被遮挡后沿用目标记忆和夹持反馈。阶段顺序、运动限幅、动态避障、姿态求解和终止检查仍由程序负责。训练没有联合微调原始图像编码器、大语言模型或关节控制器。

## 操作与复核

- [物理场景](../rua/visual_scene.py)在两块倾斜支座和桌面放置四个可操作物体，包含六边形、切角长条、24 边近圆柱和不对称随机凸包。顶面轮廓被挤出为碰撞网格，底部使用内接平足以稳定多点接触。外侧物体的横滚和俯仰绝对值分别为 0.07 至 0.18 弧度，偏航为 ±1.1 弧度以内。两处近区由早期不可达位置改为横坐标 ±0.315 m、纵坐标 −0.18 m。
- [抓取搜索](../rua/shape_grasp.py)融合标定 RGB-D、分色与体素采样，在顶面上评估 91 个夹爪朝向，根据开口宽度、两侧接触覆盖和旋转代价选取候选，检查逆运动学。接近时拒绝被夹爪裁切后面积锐减或方向突变的估计。侧视确认只在复测中心与原抓取点相距不足 10 mm 时刷新观测时间。定位失败仍会停止。
- [全程控制](../rua/multitask_task.py)沿用滚动曲线避障，搬运到水平落区时在 28 步内插值调平工具。检查任务保留原姿态。归位前用两次球心观测和仿真器已知的振荡频率预测下降至撤离期间的水平间隙，在高处等待可用时段。该模型不能预测未知物体的任意运动。
- [版本 13 回放](../rua/episode.py)从种子和指令重跑策略，核对场景、视觉观测、关节、动作、接触与事件，忽略采集时钟。除末尾三次视觉检查外，成功还要求起提、运输、放置全程持有正确对象，其中心曾高于 170 mm，最终目标误差不超过 22 mm，其余物体位移不超过 10 mm，均已释放且速度达标。检查归位的物体即使初始位置正确也必须完成实际起提。
- 目前仅支持颜色可分、有可见近水平顶面且开口落在 34 至 65 mm 的物体。未验证透明物、柔性物体、任意凹面、倒置侧抓或整臂连续无碰撞。基准观测是理想标定的仿真图像。

## 物理验收与对照

[汇总结果](../benchmarks/results/phase18/scorecard.json)按固定场景编号去重。开发中看过的回合和新增场景分开报告。每次视觉中断都在第 8 步停止，单独统计，不计入抓放成功率。分任务和分轮廓的原始二元数组包含中断回合，分别表示完成数与总回合数。

| 试验 | 完成 | 说明 |
|---|---:|---|
| [初版](../benchmarks/results/phase18/heldout/report.json) | 9/20 | 10 次观测过期，1 次撤离间距不足 |
| [增加侧视确认](../benchmarks/results/phase18/active/report.json) | 19/20 | 同一组 20 个场景，仍有 1 次撤离间距不足 |
| [另测红色目标](../benchmarks/results/phase18/fresh/report.json) | 10/10 | 位置、形状和任务变化，目标颜色固定 |
| [新增混色场景](../benchmarks/results/phase18/transfer/report.json) | 10/10 | 四种颜色、五种任务、四种轮廓 |
| [等待安全时段](../benchmarks/results/phase18/windows/report.json) | 2/3 | 一次遮挡导致球心观测过期，保护停机 |
| [等待期间补侧视](../benchmarks/results/phase18/return/report.json)与[混色归位](../benchmarks/results/phase18/transfer_window/report.json) | 4/4 | 覆盖全部受影响的动态检查任务 |

最终汇总采用侧视组、红色组、混色组的结果，并用最终策略复测的 4 条动态检查结果替换相同编号的旧结果。共 44 个不同场景，包含正常操作 20/20、动态障碍操作 20/20、视觉中断停机 4/4。最小仿真余量 71.7 mm，为末端到球心距离减去球半径和 40 mm 工具包络。44 个场景均通过回放，不能据此推断任意物体或真实机器人的成功率。上述分组是不同开发阶段的回归证据，不能将表中各行直接相加。

原有测试 357 项和 114 个子测试通过。第十八阶段增加 [11 项测试](../tests/test_phase18.py)，覆盖训练复现、数据泄漏、异常动作、指令冲突、物体排列、姿态、动作边界、归位时段、视觉中断和回放篡改。Chrome 实测桌面及 390 像素窄屏，下载后导入三维检查器，212 步和 59 个观测时点复核通过。

## 复现

在项目根目录运行。MuJoCo、SciPy、NumPy 及浏览器测试依赖沿用上一阶段的 .venv-bench。下列命令将复训结果写入新目录。工作台、回放和物理评估读取仓库中验收过的 actor.json，避免复训覆盖原始策略。测试对两组模型参数做数值比较。各项基准可以单独执行。

```bash
P=.venv-bench/bin/python
D=benchmarks/results/phase18
OUT=$(mktemp -d)
"$P" -B benchmarks/dataset18.py "$OUT/corpus"
"$P" -B benchmarks/train_phase18.py "$OUT/corpus" "$OUT/actor.json"
"$P" -B benchmarks/run_phase18.py "$OUT/heldout" --baseline --untimed
"$P" -B benchmarks/run_phase18.py "$OUT/active" --untimed
"$P" -B benchmarks/run_phase18.py "$OUT/fresh" --fresh --untimed
"$P" -B benchmarks/run_phase18.py "$OUT/transfer" --transfer
"$P" -B benchmarks/run_phase18.py "$OUT/return" --windows
"$P" -B benchmarks/run_phase18.py "$OUT/transfer_window" --transfer-window
"$P" -B benchmarks/audit_phase18.py "$OUT" "$OUT/scorecard.json"
"$P" -B benchmarks/check_phase8_ui.py "$OUT/ui" --multitask --seed 192016
"$P" -B -m rua.episode "$D/ui/visual.json"
"$P" -B -m pytest -q tests
```

[场景清单与运行器](../benchmarks/run_phase18.py)在执行前固定测试对象、任务和扰动。每组 report.json 保留所有成败记录，traces.jsonl 保存压缩后的仿真动作与夹持状态，字段依次为阶段、执行后末端位置、四维命令、持有物体标识。完整事件在每次试验时序列化后立即独立重放。只有工作台示例保留完整前端回合文件。物理测试轨迹与训练集隔离。

[汇总程序](../benchmarks/audit_phase18.py)检查清单、去重、轨迹长度、误报与视觉中断停机。若重新评估，须保留所有预定场景，包括无可行抓取和观测中断，不能只汇总成功回合。旧版本回放依赖相同的场景、模型文件与数值环境。未对控制频率、硬件安全性或实体操控成功率作出结论。
