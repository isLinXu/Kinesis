# Kinesis 第八阶段 · 视觉自主抓放与世界模型校准

## 运行入口

仓库根目录使用已安装 MuJoCo、SciPy、NumPy、OpenCV 的项目环境。命令加载本轮冻结的校准参数。省略最后一个选项仍可使用原始 JEPA 和位置伺服。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco --transition-bank benchmarks/results/phase8/bank.json
```

打开[任务与迁移](http://127.0.0.1:8790/mission.html)，在「视觉自主抓放」中操作。

1. 场景填 876，点击「读取场景」。点选相机图中的左侧物块，或在本地 Grounding-DINO 就绪后输入 `blue square.`，点击「按词选取」。词义或颜色证据有歧义时保留人工选择。
2. 选择「校准 JEPA」和「接近中移位 18 mm」，点击「抓放到 B 区」。观察前后两幅图、预测误差、重新定位次数和三帧确认结果。
3. 点击「下载回合」，在[回合检查器](http://127.0.0.1:8790/inspector.html)打开 JSON，检查接近途中退回、重新观测、起提、释放等阶段。点击「复核原回合」从初始场景重新执行物理指令与相机测量。

[桌面工作台](../benchmarks/results/phase8/pick.png) · [手机宽度](../benchmarks/results/phase8/mobile.png) · [三维回放](../benchmarks/results/phase8/review.png) · [可导入的回合](../benchmarks/results/phase8/visual.json)

## 控制与证据

[场景生成器](../rua/visual_scene.py)为每个种子生成两个无语义名称、无别名的方形截面物块，改变颜色、位置、高度、宽度和质量。初始物块左右分离。固定顶视相机输出 304 × 192 的 RGB-D 图。目标区为已知桌面坐标 B 区。运行时创建独立 MuJoCo 实例，不影响主工作台的控制器。所有实验仅限仿真。

[控制器](../rua/visual_pick.py)读取相机、工具中心点位置与速度、夹爪开度、接触和碰撞反馈。控制输入不含物体名称、真实位姿、质量、随机种子或几何编号。初始选择按画面左右排序，后续使用外观与高度重新关联。物体真值仅用于场景生成、测试扰动、记录与独立评分。界面试验通过 RUARuntime.step_once 执行，批量实验直接调用同一物理适配器，跳过界面和其他设备开销。

- 通过桌面平面分割与顶面点云估计中心和尺寸。尺寸来自顶面矩形，避免把物体侧壁投影算进宽度。
- 首次复查移位超过 6 mm 时重新采样，超过 45 mm 时阻断。接近途中再检查一次，检测到移位或遮挡则退到侧后方，重新采集两帧，稳定后再接近。再次丢失时终止。
- 搬运期间持续检查双指接触。释放后移出相机视野，间隔三个控制步采集三帧。目标中心须在目标点 35 mm 内，邻物偏移不超过 12 mm，三次目标位置相对第一帧的变化不超过 4 mm。失去夹持或证据不足时不声明成功。
- [回放](../rua/episode.py)使用物理版本 4，恢复带种子的场景，核对关节、夹指接触、物块姿态、每次视觉观测与最终落位。旧版本继续按原后端处理。版本 4 的扰动从工作台注入，检查器仅复核原记录。
- `POST /v1/vision/pick` 接受 `{"action":"preview","seed":876,"prompt":"blue square."}` 或 `{"action":"run","seed":876,"selection":0,"mode":"calibrated","fault":"late_shift"}`。selection 是初始画面从左向右的索引。模式可选 servo、jepa、calibrated。省略 fault 即无扰动。接口不接收驱动、任意轨迹或模型路径。

## 世界模型如何参与决策

[动作预测](../rua/visual_pick.py)在每个 40 ms 控制步比较三种位移幅度和一个补偿当前速度的候选。JEPA 使用屏蔽物体状态的上下文，对每个候选预测下一步工具位移。减去相同夹爪动作下的零平移动作预测，抵消基线漂移。按预测终点到当前技能目标的距离及动作幅度排序。空载位移上限 17 mm，持物时 14 mm。预测与指令位移偏离超过 12 mm 或数值异常时回退到位置伺服。

[经验库](../rua/transition_bank.py)累积九维特征的二阶统计量和实际运动残差，用岭回归校准三维位移。冻结 JEPA 权重，仅更新其位移读出后的残差。训练采集固定使用三个幅度候选，评估加入速度补偿。界面回合保留每步候选代价、选择、预测和回退标志。批量训练保留场景与汇总统计，避免保存所有图像。

[批量流程](../benchmarks/run_phase8.py)使用多进程独立仿真。训练、验证、复核种子在每轮内不重叠，加载旧库后拒绝重复训练种子。输出目录必须尚未创建。最初的[三候选试验](../benchmarks/results/phase8/pilot.json)说明预测误差下降并不必然改变动作选择。加入速度方向补偿后，通过独立场景比较三种控制器。评估程序将同一场景中的成功退化或误报判为 reject。全部候选任务成功、预测改善超过 5%、步数增加不超过 5% 且平均落点误差增加不超过 0.5 mm，才标为 candidate。其他情况保留原策略。不会自动加载或覆盖工作台参数。

## 复现与增量更新

```bash
.venv-bench/bin/python -B -m pytest -q tests
.venv-bench/bin/python -B benchmarks/run_phase8.py /tmp/kinesis8-run --workers 7 --evaluation-start 81000
.venv-bench/bin/python -B benchmarks/run_phase8.py /tmp/kinesis8-next --base benchmarks/results/phase8/bank.json --workers 3 --start 100 --count 8 --size 6 --evaluation-start 101000
.venv-bench/bin/python -B benchmarks/check_phase8_faults.py /tmp/kinesis8-faults.json
.venv-bench/bin/python -B benchmarks/check_phase8_language.py /tmp/kinesis8-language.json
.venv-bench/bin/python -B benchmarks/check_phase8_ui.py /tmp/kinesis8-ui
```

语言测试需要已缓存的 Grounding-DINO 权重，浏览器测试需要 Chrome 与 Playwright。仅评估冻结库时使用 --base 和 --count 0。跨轮管理时另行保留历次评估种子，防止后续纳入训练。校准参数只适用于本实验的 40 ms 控制周期和物理配置。

## 本轮证据

[主实验](../benchmarks/results/phase8/report.json)共 208 回合。64 个采集场景全部完成，形成包含 12,061 条转移统计的[冻结库](../benchmarks/results/phase8/bank.json)。验证和复核分别使用从 81000 和 91000 开始的 24 个新种子，每组 12 个无扰动、6 个初始移位、6 个接近中移位。三种方法在相同场景上各执行一次，共 144 次评估。物理真值复核未发现误报。

| 控制方法 | 验证成功 | 复核成功 | 平均控制步数 | 平均落点平面误差 |
|---|---:|---:|---:|---:|
| 位置伺服 | 24/24 | 24/24 | 196.02 | 2.011 mm |
| 冻结 JEPA | 24/24 | 24/24 | 193.19 | 2.066 mm |
| 校准 JEPA | 24/24 | 24/24 | 193.19 | 2.020 mm |

在校准策略实际执行的同一批动作上，逐回合计算工具中心点一步位移预测的均方根误差，再对回合取平均。验证组从 4.0415 mm 降到 0.6035 mm，复核组从 4.0448 mm 降到 0.6005 mm。校准策略每回合平均约 36 步改变了伺服动作。三组成功率相同，现有实验无法证明校准能提高任务成功率。模型只预测下一步工具运动，尚未预测物体接触演化或多步抓取结果。

[增量实验](../benchmarks/results/phase8/increment/report.json)另采集 8 个场景，累计 72 个场景、13,555 条转移。两组各 6 个新种子共 36 次对照评估均成功。[增量库](../benchmarks/results/phase8/increment/bank.json)通过候选门槛，保留原库供对照与回滚。该实验验证了断点续训和评估流程。样本量仍小，尚未验证长期分布漂移下的持续收益。

[早期遮挡实验](../benchmarks/results/phase8/occlusion_before.json)中，退回原位后再次接近会重复挡住目标，校准组有 7 个场景停止。早期报告沿用当时较宽松的候选判据，仅用于诊断。[修复后复测](../benchmarks/results/phase8/faults.json)从侧后方复查，7 个场景均通过执行和回放。初始目标不可见、超限移位、滑落和末端失明四个反例均未报成功。末端失明时物块实际已落稳，控制器因缺少视觉证据仍拒绝确认。

[本地语义测试](../benchmarks/results/phase8/language.json)中，Grounding-DINO 对蓝色和绿色物块均返回了蓝色方块标签，绿色得分甚至更高。颜色一致性检查排除绿色物块后才执行。当前结果依赖固定标定、对比鲜明的两个物块、已知目标区及若干关键帧复查。尚未覆盖任意类别、持续视频跟踪或实体设备。

[自动化测试](../tests/test_phase8.py)覆盖歧义、观测缺失、参数边界、经验库合并、准入与回放。Chrome 在种子 876 的接近中移位场景完成一次重新定位，下载回合并导入检查器，复核 9 帧观测与落位。390 像素宽度下无横向溢出。
