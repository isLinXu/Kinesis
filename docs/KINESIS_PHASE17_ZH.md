# Kinesis 第十七阶段 · 多模态模型、斜面抓取与离线策略学习

## 本地体验

在项目根目录启动服务。默认从 `~/Models/Qwen3-VL-2B-Instruct` 加载本机权重，也可设置 `KINESIS_QWEN_DIR`。不自动下载模型，不上传图像。验收环境使用 Transformers 5.21.0、PyTorch 2.14.1、MuJoCo 3.3.7、SciPy 1.18.1、NumPy 2.5.5，推理使用 CPU 和 float32。基础依赖中的 Transformers 最低版本未保证包含 Qwen3-VL。

```bash
HF_HUB_OFFLINE=1 .venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco
```

打开[工作台](http://127.0.0.1:8790/mission.html)，选择「Qwen3-VL · 斜面抓取」，场景输入 170000，保留“麻烦把红色的那根挪到右边，谢谢”。读取场景，检查物体、落区与开口，再选「移动障碍物」并执行。下载回合后导入[三维检查器](http://127.0.0.1:8790/inspector.html)复核。实测 217 步、60 个观测时点，目标落位稳定。

[桌面截图](../benchmarks/results/phase17/workbench/pick.png) · [窄屏截图](../benchmarks/results/phase17/workbench/mobile.png) · [三维复核](../benchmarks/results/phase17/workbench/review.png) · [示例回合](../benchmarks/results/phase17/workbench/visual.json)

`POST /v1/vision/pick` 接收以下请求。将 action 换为 preview 即可预览。fault 支持 null、obstacle 和 blind。所有动作仅在独立的 Panda 仿真中运行，motion_authorized 始终为 false。

```json
{"action":"run","foundation":true,"seed":170000,"prompt":"请把红色那块放到右边","fault":"obstacle"}
```

## 从图像到动作

1. [本地模型](../rua/foundation.py)读取顶视 RGB、原始指令和视觉检测到的两个颜色，比较两个物体与两个落区的四种组合及拒答项。只在五个选项内归一化。最高分低于 0.55、拒答、旧版语言策略无法唯一解析或双方不一致时拒绝执行。该分数不代表抓取成功概率。请求不能传入模型路径、外部位姿或替代模型分数。
2. [三视角重建](../rua/reconstruction.py)按相机内外参反投影横向偏置 0、±0.22 m 的深度图，按色分组，要求至少两个视角，做 2 mm 体素去重和随机采样平面拟合。主轴、短轴和法线构造工具坐标系，检查开口和两处逆解。[场景](../rua/visual_scene.py)独立随机化长条的横滚、俯仰和偏航。横滚和俯仰绝对值在 0.055 至 0.145 弧度内。仅覆盖顶面可见、颜色可分、能从上方夹取的长条。没有验证倒置、侧向进给、任意网格或真实相机噪声。
3. [像素动作头](../rua/pixel_actor.py)用颜色词索引可训练查询，直接对初始 RGB-D 像素做注意力池化，结合当前末端位置输出三轴接近位移。[训练脚本](../benchmarks/train_pixel_actor.py)对无扰动成功示范做配色增强，只用动作损失反向传播到查询、接近高度和增益。相同颜色像素按数量及坐标和压缩。每步与几何条件下的行为克隆动作比较，偏差超过 2 mm 就采用后者。端到端训练范围限于接近段。Qwen 权重冻结，抓取旋转、阶段切换和安全检查由独立模块负责。
4. [离线学习](../rua/offline_policy.py)使用两个训练种子、8 条经回放检查的轨迹。5 条成功示范提供 1,074 步径向速度回归与分阶段夹爪标签。2 条路径阻塞、1 条观测过期也进入离线 Q 迭代。按观测、遇阻、终止构建无环决策过程，对日志内动作平均 Bellman 目标，折扣 0.98，终止奖励 ±1，每步成本 0.0005。选出每四步观察、遇阻升至 0.38 m。动作选项来自历史策略组合，样本少且选项相关，无法分离各选项的因果贡献。
5. [运输控制](../rua/foundation_task.py)按最近两次球心观测估计速度，最多外推八步。每个运输控制周期评估 15 条三次贝塞尔曲线，按长度、二阶差分和余量排序，在相对坐标系检查 24 段扫掠距离，再执行局部动作。末端与球心的规划间距至少 180 mm。另行统计仿真末端到球心距离减去球半径和 40 mm 工具包络后的余量。未证明整臂避碰、关节加加速度上界或实时运行。
6. [版本 12 回放](../rua/episode.py)以种子重建场景，使用记录的选项分数重新检查指令并重跑控制器，逐事件对比视觉帧、命令、轨迹、指垫和物理状态，忽略采集时钟。成功还要求落点、非目标物体位移、释放及速度通过独立物理判据。回放依赖当前策略文件和仿真版本，不重跑大模型，不能证明所记录分数的来源。

## 验收与边界

- [模型输出](../benchmarks/results/phase17/ground.json)覆盖四条中英文指令。种子 170000 至 170003 的四个物体与落区组合均选对。每个场景复用一次推理结果，分别测试正常、移动球体、视觉中断。
- [主实验](../benchmarks/results/phase17/attention.json)正常与移动障碍各 4 次成功，4 次中断均于第 8 步停止。8 次成功运输中，接近段采用像素动作 160 步，回退 10 步。动态障碍最小仿真余量 82.4 mm。[关闭像素动作头的对照](../benchmarks/results/phase17/report.json)成功数和总步数相同，尚未观察到成功率提升。
- [独立几何检查](../benchmarks/results/phase17/probe.json)用 171000 至 171031 共 32 个新场景、64 个物体，对比仿真真值。抓取点误差中位数 0.5931 mm，最大 0.9987 mm。法向角误差最大 0.1137°。像素动作与真值方向参考首步相差最多 0.1679 mm。此检查不调用大模型，也不计入抓放回合。
- [第二组模型输出](../benchmarks/results/phase17/transfer.json)和[同侧搬运](../benchmarks/results/phase17/same_side.json)覆盖 172000 至 172003 的蓝、黄物体。4 条指令都匹配，8 次正常或带障碍的抓放均通过，4 次视觉中断均按预期停止。这组最小余量为 133.7 mm。两组共 8 个独立场景、24 个主策略回合，另计 12 个对照回合。8 个场景都来自同一模拟器和同一物体族。
- 本轮验收中，原有套件 349 项及 114 个子测试通过，[新增套件](../tests/test_phase17.py)另跑 8 项通过。Chrome 覆盖工作台、390 像素窄屏、下载及导入复核。导出的 217 步回合再次通过命令行回放。

## 复现流程

从项目根目录运行。输出写入新目录，已有文件不会被覆盖。训练与评估解耦，主运行时和回放读取仓库中已验收的 policy.json 和 pixel.json。复训后先比较两组参数；如需替换策略，保留原文件以便复核历史回合。没有本地大模型时可跳过 ground_phase17 和浏览器脚本，评估命令直接读取仓库中的 ground.json 与 transfer.json。

```bash
export HF_HUB_OFFLINE=1
P=.venv-bench/bin/python
D=benchmarks/results/phase17
OUT=$(mktemp -d)
"$P" -B benchmarks/collect_phase17.py "$OUT/demos.json"
"$P" -B -m rua.offline_policy "$OUT/demos.json" "$OUT/policy.json"
"$P" -B benchmarks/train_pixel_actor.py "$OUT/demos.json" "$OUT/pixel.json"
"$P" -B benchmarks/ground_phase17.py "$OUT/ground.json"
"$P" -B benchmarks/ground_phase17.py "$OUT/transfer.json" 172000 --transfer
"$P" -B benchmarks/run_phase17.py "$D/ground.json" "$OUT/baseline.json" --baseline
"$P" -B benchmarks/run_phase17.py "$D/ground.json" "$OUT/attention.json"
"$P" -B benchmarks/run_phase17.py "$D/transfer.json" "$OUT/same_side.json" --transfer
"$P" -B benchmarks/probe_phase17.py "$OUT/probe.json"
"$P" -B -m rua.episode "$D/workbench/visual.json"
"$P" -B benchmarks/check_phase8_ui.py "$OUT/browser" --foundation --seed 170000
"$P" -B -m pytest -q tests
```

该流程没有连接相机、实体机械臂或外部推理服务。控制步长 40 ms 为仿真时间。成绩仅适用于当前颜色、几何、标定、故障类型及种子范围。
