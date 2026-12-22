# Kinesis 第十三阶段 · 任务图规划与自主技能发现

## 复现连续两次失抓后的取件

在项目根目录启动本地仿真服务。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json \
  --object-world benchmarks/results/phase10/calibrated/world.json \
  --lift-horizon benchmarks/results/phase12/course/candidate.json
```

在[任务与迁移](http://127.0.0.1:8790/mission.html)选择「任务图 · 多层取件」，输入场景 710000，读取画面，点选左塔，选择「连续两次失抓」并执行。两块上层物体先后移到左侧两个暂存位，底层物体在两个不同中转位失抓，最终直接送至右侧交付区。下载回合后可在[三维回放](http://127.0.0.1:8790/inspector.html)复核。

[工作台截图](../benchmarks/results/phase13/ui/pick.png) · [窄屏截图](../benchmarks/results/phase13/ui/mobile.png) · [三维复核](../benchmarks/results/phase13/ui/review.png) · [783 步示例回合](../benchmarks/results/phase13/ui/visual.json)

接口沿用 `POST /v1/vision/pick`。预览发送 `{"graph":true,"seed":710000,"action":"preview"}`，执行发送 `{"graph":true,"seed":710000,"action":"run","selection":0,"fault":"double_drop"}`。左右塔分别选择 0 和 1。场景层数为 `1 + seed % 3`，可切换 710001 和 710002 测试一层、两层。仅调用隔离的 MuJoCo 仿真。旧版堆叠任务仍使用版本 7。

## 规划和执行

- [任务图](../rua/task_graph.py)根据 RGB-D 顶面高度和 6 cm 层高生成每列的阻挡关系。隐藏层先分配匿名槽位，露出后再绑定顶面颜色。多个目标共用的前置任务只调度一次。对目标的依赖闭包做拓扑排序，并为全部中间步骤预留不同落点。检查未知依赖、环、冲突目标和暂存位不足。
- [闭环执行](../rua/graph_task.py)只执行当前计划首步。每次回到观测位后复查邻塔、已停放物和新露出的目标，再计算剩余依赖。计划记录包括动作、路线、物体图和剩余节点。若主视缺失，按需补充左右视角。成功交付需要三帧稳定落位。
- 只有中转夹持复核时的失抓允许恢复。重新张爪、退回观测位，要求连续两帧在失抓点 5 cm 以内定位到同一目标，帧间位移不超过 4 mm。排除失败路线和邻近其他物块的中转位，按路径长度选取可用中转位，耗尽后尝试直达。最多两次重规划，总上限 1,500 个控制步。碰撞、身份歧义或观测不完整时停止。
- [回放](../rua/episode.py)重建物理场景，逐步检查指垫、机械臂、物体和相机证据。对于成功声明，还以观测序列重新规划，检查动作顺序、夹持状态及任务图快照。独立物理判据核对目标、暂存物与未操作塔中所有物体。失败回合只复核物理和观测证据，未独立推断每一种失败原因。

## 技能来源和验证

用第十二阶段场景 610000 的已复核回合，将连续控制步压缩为动作段。先核对夹持状态，以观测和失败为边界，枚举重复至少两次且改变状态的连续片段。只保留每对起止状态的最长候选，得到 [35 个重叠片段](../benchmarks/results/phase13/skills.json)。执行时按状态契约广度优先搜索抓取和放置两段，按路线插入中转复核，坐标由当前观测和任务目标绑定。技能库仅包含已知动作名与证据计数，不加载生成代码。库从项目内固定路径读入，复现回放时应保留同一份库。

本轮证据来自一个演示回合中的两次成功搬运。重复次数不能代表独立示范数。底层动作、状态契约、恢复条件和中转位仍由工程定义。符号层支持多目标和任意有限层数，在 1,500 层上做过分解测试。物理执行只覆盖两列等高、颜色可区分、对齐的方块，单次从一列取底层。相机高度过滤与两个暂存位限制实测范围为一至三层。尚未验证任意形状、同色遮挡、非对齐堆叠及实体设备。

## 结果与命令

[第一批](../benchmarks/results/phase13/paired.json)和[留出批](../benchmarks/results/phase13/holdout.json)各用六个新种子，覆盖左右选择和三种高度。每个种子各做无扰动、主视遮挡、一次失抓和两次失抓。完整策略 48/48 通过独立落位检查，其中连续两次失抓 12/12 完成。同场景把重规划限制为一次，12/12 在第二次失抓后按预算停止。该对照只测恢复预算的作用，不能用于估计技能挖掘的单独收益。

[五条主运行时复核](../benchmarks/results/phase13/audit.json)中，无扰动、主视遮挡和两次失抓通过，移障后失明与邻塔移位均因可见物体数不符而停止。负例均未被判为成功。[汇总](../benchmarks/results/phase13/verification.json)由验证脚本重建技能库、复核浏览器回合并检查试验明细得到。

```bash
export HF_HUB_OFFLINE=1
PY=.venv-bench/bin/python
OUT=$(mktemp -d)
"$PY" -B -m rua.task_graph benchmarks/results/phase12/ui/visual.json > "$OUT/skills.json"
cmp "$OUT/skills.json" benchmarks/results/phase13/skills.json
"$PY" -B benchmarks/run_phase13.py "$OUT/paired.json"
"$PY" -B benchmarks/run_phase13.py "$OUT/holdout.json" --start 710100
"$PY" -B benchmarks/run_phase13.py "$OUT/audit.json" --audit
"$PY" -B benchmarks/check_phase8_ui.py "$OUT/ui" --graph --seed 710000
"$PY" -B benchmarks/verify_phase13.py "$OUT"
"$PY" -B -m pytest -q tests
```

省略验收脚本的目录参数即可核验仓库内的结果。新试验写入独立目录，避免覆盖已有证据。
