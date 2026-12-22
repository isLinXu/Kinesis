# Kinesis 第十二阶段 · 多步接触预测与堆叠取件

## 体验

在项目根目录运行。第十二阶段的堆叠任务需显式加载候选技能，旧任务的默认控制器保持不变。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json \
  --object-world benchmarks/results/phase10/calibrated/world.json \
  --contact-world benchmarks/results/phase11/fit/contact.json \
  --lift-horizon benchmarks/results/phase12/course/candidate.json
```

在[任务与迁移](http://127.0.0.1:8790/mission.html)选择「双堆叠 · 取底层」，场景 610000，读取后点选左侧堆叠，选择「中转时失抓」，执行「移障并取底层」。检查暂存区和交付区的物块，再下载回合，导入[三维回放](http://127.0.0.1:8790/inspector.html)。选取起提事件可查看两侧指垫法向力、预测相对位移、五步失抓评分和第五步预测总力。

[工作台](../benchmarks/results/phase12/ui/pick.png) · [窄屏](../benchmarks/results/phase12/ui/mobile.png) · [复核截图](../benchmarks/results/phase12/ui/review.png) · [可导入示例](../benchmarks/results/phase12/ui/visual.json)

沿用 `POST /v1/vision/pick`。预览提交 `{"action":"preview","seed":610000,"stack":true}`，执行提交 `{"action":"run","seed":610000,"selection":0,"stack":true,"fault":"drop"}`。选择 0 或 1 对应从左到右两组堆叠。可省略扰动，或使用 `drop`、`occlusion`、`blind`、`neighbor`。仅在隔离 MuJoCo 中运行。

## 五步接触模型

[预测器](../rua/contact_horizon.py)从双指法向力、切向力、开度、末端速度和各候选竖直动作前缀，直接预测 40、80、120、160、200 ms 后的累计相对高度变化与法向力。不同预测步各自拟合，推理过程中不读取未来触觉。失抓评分用当前触觉与候选首个动作估计随后五步内失去双侧夹持的风险。达到起提终点且不足五步的未失抓窗口不参与风险拟合。已丢失夹持的短窗口仍计为风险正例。

[滚动规划](../rua/horizon.py)对各候选修正五步物体位置与不确定性代价，计入接触支撑不足、相对滑移和失抓评分，每次只执行第一步。触觉联锁独立检查实际夹持。模型训练针对竖直起提，搬运和放置继续使用上一阶段的物体运动估计。

训练复用[第十一阶段经验包](../benchmarks/results/phase11/lifts.jsonl.gz)中最初 144 对场景。余下 48 对用于留出评估，另采集[96 对新场景](../benchmarks/results/phase12/fresh.jsonl.gz)独立复核。两种限幅各执行一次。第五步误差只对包含完整五步真值的窗口计算，早期失抓另计入评分评估。

| 评估项 | 留出 48 对 | 新增 96 对 |
|---|---:|---:|
| 第五步完整窗口数 | 1,861 | 3,692 |
| 相对高度 RMSE，刚性跟随 → 五步模型 | 1.214 → 0.948 mm | 0.867 → 0.676 mm |
| 法向力 RMSE，保持初始力 → 五步模型 | 0.510 → 0.126 N | 0.580 → 0.144 N |
| 起提失抓 Brier 分数，训练集固定失败率 → 模型 | 0.0603 → 0.0635 | 0.0603 → 0.0602 |
| 起提成功，常速 / 低速 / 自动选择 | 45 / 45 / 45 | 91 / 89 / 89 |

[稳定性评估](../benchmarks/results/phase12/stability.json)显示连续量预测误差下降，失抓评分未稳定超过固定失败率。分数仅用于仿真候选排序，不作为经过校准的安全概率。保留原起提策略，未自动部署实验参数。

## 堆叠规划与恢复

[场景](../rua/visual_scene.py)包含两个两层竖直堆叠与两个独立干扰块。每层高 60 mm，每次随机改变堆叠中心、颜色顺序和物体质量。控制器根据 RGB-D 顶面高度识别层数。主视证据不足时，使用横向偏置 −70 mm 与 +130 mm 的相机补充，按外观去重。系统在关键阶段观察物体，在运动时持续读取触觉。

[任务执行器](../rua/stack_task.py)先检查暂存、中转和交付区域，再将上层移至左侧暂存区。复查未操作物体、暂存位置和新露出的底层，随后搬运底层。中转丢失夹持时，只允许在指定低位检查点退回、重新观测两次。底层须在中转点 50 mm 内，两次位置差不超过 4 mm，暂存物块及邻物仍须满足约束。恢复时只重做未完成的取件步骤，最多一次。其他阶段失抓、邻物移动、证据缺失或第二次失败时终止。最终三帧确认两处落位，并由独立物理真值复核所有非目标物体。

[版本 7 回放](../rua/episode.py)按原步长重放关节控制和夹爪中断指令，核对每步触觉、三维场景、各视角检测及融合结果、已完成子任务顺序和物理落位。预测数组仅作为诊断记录。测试中的失抓由覆盖中转时的开爪指令产生，未直接修改物块坐标。只验证了已知尺寸、颜色可区分、固定相机和预设中转区域，未覆盖任意形状、自由堆放、任意高处滑落或真实机器人。

## 自动课程与独立验收

[接触训练程序](../benchmarks/train_phase12.py)从配对干预中提取失败动作、另一动作是否成功和困难样本优先级。双动作都失败的案例优先留档。19 对支持改用低速，7 对支持改用常速，生成低速优先的候选参数。训练只更新有限参数，恢复步骤使用预先实现且受约束的技能模板。

[三组对照](../benchmarks/results/phase12/paired.json)共 18 个种子，每个策略各执行 6 个正常、6 个主视遮挡及 6 个中转失抓任务。三组都使用相同堆叠规划与多视角观测。原一步接触模型与仅启用五步预测的模型均完成 12/18。开启任务恢复后完成 18/18。三组都没有误报成功。共同完成的 12 组平均分别为 410.75、415.67、415.67 步。主要收益来自续取流程。

[课程生成器](../benchmarks/course_phase12.py)只读取未启用恢复的五步模型失败记录，识别「上层已移走，取底层失去夹持」的任务进度，按左右案例频次生成新种子并实例化一次续取模板。它不会根据对照组的成功记录自动编写代码。课程评估与是否启用新策略分开记录。

[独立课程](../benchmarks/results/phase12/course/course.json)的 14 个新场景各运行冻结版和候选版。4 个正常或遮挡场景两者都完成，6 个失抓场景仅候选版完成，4 个移障后失明或邻物移动场景均正确中止。共 28 个回合。[评估结果](../benchmarks/results/phase12/course/evaluation.json)允许将续取参数标为候选。[最终汇总](../benchmarks/results/phase12/summary.json)将任务恢复和速度选择分别判定，不自动升级。另有[五个回放验收回合](../benchmarks/results/phase12/controls.json)，覆盖三种成功场景及两种预期停止。

## 复现

输出目录须未创建。下列脚本复用仓库中对应冻结参数与输入文件。当前环境从原始经验包重新训练得到的模型与报告逐字节一致。Chrome 测试使用 Playwright。

```bash
D=$(mktemp -d)
.venv-bench/bin/python -B benchmarks/train_phase12.py "$D/fit"
diff -qr "$D/fit" benchmarks/results/phase12/fit
.venv-bench/bin/python -B benchmarks/collect_phase11.py "$D/fresh.jsonl" --start 630000 --count 96 --workers 5
.venv-bench/bin/python -B benchmarks/stability_phase12.py "$D/stability.json"
.venv-bench/bin/python -B benchmarks/run_phase12.py "$D/paired.json" --count 18 --workers 6
.venv-bench/bin/python -B benchmarks/run_phase12.py "$D/controls.json" --audit --workers 4
.venv-bench/bin/python -B benchmarks/course_phase12.py "$D/course" --failures "$D/paired.json"
.venv-bench/bin/python -B benchmarks/check_phase8_ui.py "$D/ui" --stack --seed 610000
.venv-bench/bin/python -B -m pytest -q tests
```
