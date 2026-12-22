# Kinesis 第十五阶段 · 中文任务、双支撑与运动中视觉修正

## 运行一次完整任务

从项目根目录启动本地服务。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json \
  --object-world benchmarks/results/phase10/calibrated/world.json \
  --lift-horizon benchmarks/results/phase12/course/candidate.json
```

在[任务工作台](http://127.0.0.1:8790/mission.html)选择「中文指令 · 双支座」，输入场景 930000。保留“把圆柱放在长板右边，圆柱远离长板”，读取场景。识别结果应为蓝长板、红圆柱及两项约束。选择「连续两次移位」并执行。示例完成了 330 个控制步、7 次观测和 2 次轨迹修正。下载回合后导入[三维复核](http://127.0.0.1:8790/inspector.html)。顶视图有时会被机械臂遮挡，侧视观测及独立仿真状态用于落位核验。

[工作台](../benchmarks/results/phase15/ui/pick.png) · [窄屏](../benchmarks/results/phase15/ui/mobile.png) · [复核截图](../benchmarks/results/phase15/ui/review.png) · [可导入示例](../benchmarks/results/phase15/ui/visual.json)

同一任务可通过 `POST /v1/vision/pick` 提交。预览时将 action 改为 preview，执行时使用 run。支持省略 fault 或选用 early、late、twice、blind。

```json
{
  "semantic": true,
  "seed": 930000,
  "action": "run",
  "prompt": "把圆柱放在长板右边，圆柱远离长板",
  "fault": "twice"
}
```

## 从语义到执行

1. [语义与几何](../rua/semantic.py)从 RGB-D 提取可见顶面轮廓，用长宽比、填充率和轮廓顶点区分长板、圆柱与方块。可以按颜色、形状、初始左右位置或高度指代。高度用于区分“桌上的物体”和“支座上的物体”，不能识别任意语义类别。
2. 受控中文语法支持左右、前后、靠近、远离。多条要求用逗号、分号或“并且”连接。系统要求指代唯一、整句可解析，枚举四个落点中的有序对，筛除冲突和已知支座干涉，再按估计搬运距离选取布局。任务始终搬运长板和圆柱两件物体，先移长板复核支座，再移圆柱。语义改变落点，不改变这两个步骤的顺序。
3. 支撑估计将顶面和支座多边形投影到 1 mm 栅格。仅在实际投影交集上计算接触面积，取各接触区的凸包估计重心到边界的有符号距离。假定竖直重力、重心投影在几何中心，每个接触区至少 16 mm²，静态裕度至少 3 mm。支持凹多边形，已测试跨空隙双支撑、单侧失稳和凹口无接触。结果是几何估计，未测量支座受力。支座被遮挡时只能在移走长板后复核，复核失败停止下一次搬运。
4. [执行器](../rua/semantic_task.py)沿用已验证的抓放动作。在接近圆柱后的第 4 和第 8 个控制步读取侧视 RGB-D，并按最新目标重新计算后续接近位置。控制周期为 40 ms，对应模拟时间 160 和 320 ms。偏移超过 8 mm 时修正，超过 95 mm、身份不唯一、形状变化或画面缺失时停止。尚未覆盖最后一次采样以后发生的变化、运动中连续避障或真实硬件实时性。
5. 回放版本 10 逐步重建仿真、指垫和相机观测。成功及跟踪失明回合重新解析指令，核对跟踪采样、动作流、计划与扰动时点。独立物理判据检查落点、静止状态、空间关系及支座位移。其他失败回合检查物理和视觉一致性，未独立推断全部失败原因。

## 候选生成与验收

[技能演化](../rua/skill_evolution.py)在原抓放流程上生成有限的观测时序变体。候选每轮多一个间隔四步的检查点。候选必须在配对场景全部通过，不得减少已记录的修正次数，原流程成功时控制步数增幅不能超过 20%，且至少两项有改善。三轮共复用和执行 28 个不同试验。首次增加第 4 步解决早期移位，第二次加入第 8 步覆盖晚期与连续移位，第三次增加第 12 步未达到增益要求，保留前一版。加载时从[训练证据](../benchmarks/results/phase15/policy.json)复算选择结果。训练离线运行，未自动部署生成代码或更新神经网络。该规则依赖指定扰动任务，修正次数不能单独代表控制质量。

[留出试验](../benchmarks/results/phase15/holdout.json)使用四个不同种子和四种指令，每组包含无扰动、早期、晚期、连续两次移位和跟踪相机失明。16 次可观测任务完成，其中 12 次有扰动，共 16 次轨迹修正。4 次失明均在圆柱抓取下降前停止。[验收报告](../benchmarks/results/phase15/verification.json)检查训练与评测隔离、每组故障覆盖、计划和物理结果，并重新回放浏览器示例。完整复算试验需运行基准。

```bash
export HF_HUB_OFFLINE=1
PY=.venv-bench/bin/python
OUT=$(mktemp -d)
"$PY" -B benchmarks/run_phase15.py "$OUT/policy.json" --train
cmp "$OUT/policy.json" benchmarks/results/phase15/policy.json
"$PY" -B benchmarks/run_phase15.py "$OUT/holdout.json"
"$PY" -B benchmarks/check_phase8_ui.py "$OUT/ui" --semantic --seed 930000
"$PY" -B benchmarks/verify_phase15.py "$OUT"
"$PY" -B -m pytest -q tests
```

仓库内固定策略供运行时使用，复现命令先核对新生成的策略。省略验证脚本的目录参数可检查已保存的结果。

## 实验边界

本阶段在隔离 MuJoCo 中使用一块 130 × 50 × 60 mm 长板、两个方支座和一个直径 52 mm 的圆柱，颜色及位置随种子变化。夹爪沿长板短边闭合，无法主动旋转到任意抓取方向。物理试验未覆盖任意三维形体、同色目标、自由语言或实体机器人。技能评估只用了两个训练种子和四个独立留出种子，尚无法据此估计开放环境中的成功率。
