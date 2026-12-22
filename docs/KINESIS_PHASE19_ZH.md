# Kinesis 第十九阶段 · 接触示范、神经控制与连续操作

## 运行示例

在项目根目录使用已有的 MuJoCo、SciPy、NumPy 和 CPU PyTorch 环境。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco
```

打开[任务工作台](http://127.0.0.1:8790/mission.html)，选择「神经策略 · 连续任务」。输入场景 212000，保留“把红色放到右区；检查绿色；把蓝色放到左区”，读取场景后选「夹爪漏抓」，执行并下载回合。在[检查器](http://127.0.0.1:8790/inspector.html)中导入回合，点击复核。该例先完成红色物体，第二项漏抓后重新观察，完成绿色检查并将蓝色物体放到左区。共 592 步、69 个图像时点。检查动作要求提起再归位，未执行外观缺陷检测。

[工作台截图](../benchmarks/results/phase19/ui/pick.png) · [窄屏截图](../benchmarks/results/phase19/ui/mobile.png) · [三维回放](../benchmarks/results/phase19/ui/review.png) · [完整回合](../benchmarks/results/phase19/ui/visual.json)

使用 `POST /v1/vision/pick`，action 可选 preview 或 run，fault 可选 null、miss、slip、jam、blind。任务用中英文分号分隔，支持一到六项，按指定顺序执行。三个颜色为红、蓝、绿，目标为左、右、左近、右近区或原位检查。预览检查首个目标，后续目标在上一个动作完成后重新观测。动作仅在隔离的 CompoundPanda 中执行，接口不接受外部模型路径或物理设备地址。

```json
{"action":"run","sequence":true,"seed":212000,"prompt":"把红色放到右区；检查绿色；把蓝色放到左区","fault":"miss"}
```

## 交互数据

[采集器](../benchmarks/collect_phase19.py)驱动带质量、重力、摩擦和双侧指垫接触的 MuJoCo Panda。每次动作调用物理积分器，控制步长 40 ms，物理步长 2 ms。每个回合共享连续的物体状态，子任务之间不重置。图像在阶段起始和最多每 12 步采集一次。训练使用当前及历史最近观测，不读取未来图像。所有数据来自仿真；未连接实体设备，实体示范数量为零。

| [数据分组](../benchmarks/results/phase19/corpus/manifest.json) | 回合 | 控制步 | RGB-D 帧 | 成功回合 | 进入监督学习或离线评分的步数 |
|---|---:|---:|---:|---:|---:|
| 训练 | 18 | 9,786 | 1,141 | 17 | 8,922 |
| 验证 | 3 | 1,501 | 174 | 2 | 1,058 |
| 测试 | 3 | 1,560 | 179 | 2 | 1,082 |
| 合计 | 24 | 12,847 | 1,494 | 21 | 11,062 |

[数据规范和校验](../rua/interaction_data.py)使用无 pickle 的 NPZ。每条记录有版本、来源、会话编号、终止原因、成功标记。time 与 frame_time 使用同一时钟的秒数，frame 把控制步映射到图像。rgb 为 64×76×3 的 uint8，depth 为毫米 uint16。language 为活动指令，stage 为十阶段索引。state 的 14 维依次是三维末端位置、三维速度、夹爪开度、两侧指垫的法向和切向力、三维局部目标。action 为实际施加的三轴位移和离散夹爪命令，rotation 为目标工具旋转矩阵。after、joints、held 保存步后末端位置、七关节位置和双指夹持状态。failed 标记注入故障及其失败尝试。位置用米，角度用弧度。

[独立物理审计](../benchmarks/audit_phase19.py)只读示范里的场景种子、工具旋转和四维控制命令来驱动全新的 MuJoCo 物理场景。它不调用教师、策略网络或规划器。每个控制步检查动作前的末端位置、速度、夹爪开度和指垫载荷，以及动作后的七关节、末端位置和夹持状态。每次图像采集还重新渲染 RGB 和深度并逐像素比对。该检查用于验证记录与指定仿真器的一致性，不能用于认证真实设备。

### 实体记录的离线导入

[导入器](../benchmarks/import_phase19.py)只读取现有文件，不开启控制通道。输入清单为 JSON 数组，每项有 file 和 split，文件路径相对清单，分组为 train、validation 或 test。同一会话不能出现在多个组。外部 NPZ 按上面的规范提供，frame 由导入器计算。source 必须为 physical_declared，另需 robot_id、camera_id、calibration_id 和唯一 session。外部数据需预先完成标定、坐标统一和图像配准，控制周期 40±10 ms，最近可用帧不超过 80 ms，连续两步的末端反馈偏差不超过 2 mm。标识和声明无法独立证明硬件来源。导入流程仅用临时合成夹具验证。

```bash
P=.venv-bench/bin/python
"$P" -B benchmarks/import_phase19.py external_manifest.json external_corpus
mkdir external_fit
"$P" -B benchmarks/train_phase19.py external_corpus external_fit --external
```

外部数据与仿真数据分别训练，三个分组都需要可训练的成功轨迹。输出保存在独立目录，不自动部署。

## 统一策略和恢复机制

- [网络](../rua/interaction_policy.py)共 13,889 个可训练参数。卷积编码 RGB-D，语言分支编码颜色与任务，状态分支接收本体、触觉及局部目标。融合层加入阶段信息，预测位置与速度增益、夹爪类别、下一步接触和水平位移。共享语言编码器还对三个分色区域打分并预测任务。候选分数与解析结果不一致时拒绝执行。位移由网络预测的增益结合位置误差和速度计算，夹爪类别必须符合阶段约束。
- [训练](../benchmarks/train_phase19.py)使用 AdamW 训练 40 轮，以验证集动作误差、指令匹配、夹爪准确率和接触 F1 选取第 25 轮。失败回合和成功回合中的故障尝试不作为动作模仿标签。模型保留显式语言解析、视觉分割、几何目标和阶段控制，没有联合学习关节逆解或自由语言生成。
- [测试结果](../benchmarks/results/phase19/fit.json)中，两个成功测试回合的 1,082 步动作位移与教师相差 0.00764 mm RMS，夹爪准确率 100%，接触 F1 约 0.994。将图像张量清零后位移误差约 0.115 mm，去掉语言后约 0.0123 mm。消融保留几何目标和阶段；接触 F1 在图像清零后略升。教师动作拟合精度不能代表实体定位精度，测试量也不足以说明每个模态都能提高任务成功率。
- [非凸抓取](../rua/concave.py)融合三视角顶面点，在 45 个夹爪方向和 11 个局部偏置上检查两侧指垫支撑、中心空隙及周边空间。[场景](../rua/visual_scene.py)用同一刚体的多个非重叠长方体表示 T 形、工字形、阶梯形和叉形，保留凹槽。额外的偏置 T 形只出现在闭环测试。当前范围为平放、有可见顶面、颜色可区分的刚体，随机偏航约 ±43°。
- [任务执行器](../rua/interaction.py)检查目标区域占用，完成后用三次视觉复测和独立物理判据确认正确物体被实际提起、释放、邻物和已完成目标保持稳定。漏抓或低位滑脱时撤离、重新观察、重算抓取点，只重试当前任务一次。高位失抓、视觉中断、目标区域被占用或重试耗尽时停止。重试次数、事件和指垫载荷写入版本 14 回合。[回放](../rua/episode.py)从种子重跑并比较物理事件。依赖当前模型与数值环境。

## 闭环验收

[预定场景](../benchmarks/run_phase19.py)与示范采集种子不重叠。[验收报告](../benchmarks/results/phase19/report.json)记录 10 个回合、5,223 步、28 个完成的子任务。8 个可完成场景全部完成，包括两次漏抓与两次低位滑脱后的重抓。持续故障在第一个子任务完成后重试一次并停机，视觉中断在第 8 步停机。两个保护性停止单独计数。最长回合 213003 完成五项任务，共 902 步。10 个回合均进行了独立重放。闭环结果限于预定任务和仿真环境。

## 复现与回归

在仓库根目录执行。采集和复训输出到独立目录，运行器与回放使用仓库内已验证的 [网络权重](../benchmarks/results/phase19/network.npz)。使用相同 CPU 数值环境时，复训参数逐数组一致。在其他数值环境中请单独比较参数及回放结果。

```bash
P=.venv-bench/bin/python
D=benchmarks/results/phase19
OUT=$(mktemp -d)
"$P" -B benchmarks/collect_phase19.py "$OUT/corpus"
"$P" -B benchmarks/audit_phase19.py "$OUT/corpus" "$OUT/audit.json"
"$P" -B benchmarks/train_phase19.py "$OUT/corpus" "$OUT"
"$P" -B benchmarks/run_phase19.py "$OUT/report.json"
"$P" -B benchmarks/check_phase8_ui.py "$OUT/ui" --sequence --seed 212000
"$P" -B -m rua.episode "$D/ui/visual.json"
"$P" -B -m pytest -q tests/test_phase19.py
"$P" -B -m pytest -q tests
```

[专项测试](../tests/test_phase19.py)覆盖记录损坏、外部时间同步、跨组重复、候选间隙、非凸轮廓、指令冲突、区域排列、回放篡改及闭环报告。Chrome 测试包含桌面、390 像素窄屏、回合下载、三维导入和物理复核。执行时间为离线仿真耗时，没有验证实体控制周期。

基于 `9d116e9` 的隔离副本分批运行，原有 327 项测试及 97 个子测试通过，新增 9 项专项测试通过。[逐回合审计结果](../benchmarks/results/phase19/audit.json)覆盖全部 24 个仿真回合、12,847 个控制步和 1,494 个 RGB-D 时点。审计按采集时的数值精度恢复夹爪命令，逐步核对关节状态、接触与持物信号，并逐帧核对图像。每个回合至少有 75 步记录到持物状态。
