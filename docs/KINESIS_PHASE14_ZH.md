# Kinesis 第十四阶段 · 空间推理、多目标重排与持续技能学习

## 在工作台重现移位恢复

从项目根目录运行本地服务。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json \
  --object-world benchmarks/results/phase10/calibrated/world.json \
  --lift-horizon benchmarks/results/phase12/course/candidate.json
```

打开[任务工作台](http://127.0.0.1:8790/mission.html)，选「偏移堆叠 · 四物重排」，读取场景 830000。点选希望最后排在左侧的那一组，示例选择原左塔。选择「已放物块移位」并执行。第二次搬运完成后，仿真将第一件物块移入另一个目标位。机器人从画面重新识别该物块，复查稳定性并重排剩余动作。示例共 809 个控制步、9 次观测、5 次搬运。

[工作台](../benchmarks/results/phase14/ui/pick.png) · [窄屏](../benchmarks/results/phase14/ui/mobile.png) · [三维复核](../benchmarks/results/phase14/ui/review.png) · [可导入回合](../benchmarks/results/phase14/ui/visual.json)

## 用空间约束定义目标

沿用 `POST /v1/vision/pick`。预览提交 `{"action":"preview","seed":820002,"spatial":true}`。执行时可以传入自定义约束。

```json
{
  "action": "run",
  "seed": 820002,
  "spatial": true,
  "selection": 0,
  "fault": "shift",
  "goals": [["R1","left","L1"],["L0","far","R0"]]
}
```

L、R 为起始左右堆，0、1 为底层和顶层。示例要求原右上块在原左上块左侧，两个底层块相距超过 30 cm。各项取交集，可用 left、right、front、behind、near、far。方向阈值为 5 cm，前方是负 Y，近距小于 20 cm。目标缺省时按 selection 指定哪一堆放左边，底层块在前、原同堆物块相邻。指定 goals 时由约束确定布局。故障可省略，也可选 shift、occlusion 或 blind。

[空间规划器](../rua/spatial.py)在四个固定落点的 24 种分配中选取满足约束且初始估计总搬运距离最短的一种。底层露出前用上层投影估计初始位置。广度优先搜索以实际占位、可见性和一个暂存位生成动作序列，能处理循环换位。每次只执行第一步，保留目标布局，重新观测后从当前状态再次搜索。无法满足的目标在控制前拒绝。

[执行器](../rua/spatial_task.py)在两列各两层、水平偏移 15–19 mm 的方块上运行。露出底层后按颜色排除已知物块，再核对上下层的投影重叠率和中心偏移。已知方块边长为 50 和 58 mm。重叠率低于 50%、任一轴偏移超过 25 mm、目标身份不唯一或观测不完整都会停止。邻近的已放物块发生位移后，要求连续两次位置差不超过 4 mm，最终三帧确认全部目标。中途变化在搬运间隙检测，持续运动和抓取途中避障未做验证。

## 技能迁移与淘汰

- [训练结果](../benchmarks/results/phase14/train.json)记录四个种子上两种底层关联策略的配对结果。沿用旧版 12 mm 对齐阈值的策略 0/4 完成，按重叠面积关联的策略 4/4 完成。两者共用第十三阶段抓放动作。
- [技能历史](../benchmarks/results/phase14/history.json)按策略记录最近八个不同种子的表现。至少四个种子且包含左右两种选择时，成功率达到 80% 可启用，不高于 25% 则退役，其余保留为候选。相机失明不计入关联策略的失败。重复证据和相互矛盾的结果会被拒绝。退役只影响偏移堆叠场景，保留历史，后续独立评估达标可恢复。阈值是本轮工程设定。
- [重提取的技能库](../benchmarks/results/phase14/skills.json)来自四条复核成功的训练回合，共 16 次搬运。运行时检查来源及动作契约，要求重新组合的程序与已验证抓放程序一致。学习范围包括动作片段的跨场景复用和两种预定义关联策略的选择，未训练新的底层控制模型。
- [留出试验](../benchmarks/results/phase14/holdout.json)使用四个新种子，每个种子测试正常、已放物块移位、主视遮挡、首次搬运后失明。12 次可观测试验均完成，4 次移位均触发一次重规划，4 次失明均停止。每条试验都在新仿真中回放。结果是小规模仿真验证，尚未涉及实体设备、任意形状、同色多实例或自由语言规划。

## 验收与增量工作流

```bash
export HF_HUB_OFFLINE=1
PY=.venv-bench/bin/python
OUT=$(mktemp -d)
"$PY" -B benchmarks/run_phase14.py "$OUT/train.json" --train --demos "$OUT/demos"
"$PY" -B -m rua.skill_history "$OUT/train.json" > "$OUT/history.json"
"$PY" -B -m rua.task_graph "$OUT"/demos/*.json > "$OUT/skills.json"
cmp "$OUT/history.json" benchmarks/results/phase14/history.json
cmp "$OUT/skills.json" benchmarks/results/phase14/skills.json
"$PY" -B benchmarks/run_phase14.py "$OUT/holdout.json"
"$PY" -B benchmarks/check_phase8_ui.py "$OUT/ui" --spatial --seed 830000
"$PY" -B benchmarks/verify_phase14.py "$OUT"
"$PY" -B -m pytest -q tests
```

省略验证脚本目录参数即可复核仓库内[验收结果](../benchmarks/results/phase14/verification.json)。训练命令可用 `--start` 指定未使用的种子段。用 `python -m rua.skill_history 新批次.json --previous 原历史.json` 输出新快照。历史更新和候选筛选离线运行，运行时读取项目内固定快照，留出结果不自动写回。验收脚本从试验明细核对分组和统计并重新回放工作台样例，完整复算物理试验需运行上述基准命令。
