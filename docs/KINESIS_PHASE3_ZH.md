# Kinesis 第三阶段 · 三维复盘与闭环恢复

## 复现一次失败与恢复

在仓库根目录启动工作台。

```sh
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790
```

1. 打开[检查器示例](http://127.0.0.1:8790/inspector.html?example)。检查器定位到第 99 步。红杯右推的接近点被 Microduck 占据，控制器未执行扫动。拖动旋转三维场景，滚轮缩放，点击「复位视角」还原。俯视图支持点击选点。
2. 保留示例参数，在第 35 步把蓝块移至 (0.16, 0.04) 米。点击「闭环对照」。服务先核对原回合，再分别运行固定命令和闭环控制器。两条分支的干预时刻和物体坐标相同。
3. 查看第 44 步的恢复事件。跟踪器连续确认新位置后，控制器抬升、调整接近方向、再次下降和推动。原任务的目标点保持在 (0.07, 0.17) 米附近。播放到结束，检查原始判定、后续稳定性和其他物体的净位移。
4. 点击「保存回合」可导出当前闭环分支。点击「返回原始回合」可继续调整参数。若只需重放原命令并叠加紫色物体轨迹，选择「固定命令」。检查器独立于实时控制，暂停回放不会暂停工作台。

[原始场景截图](../benchmarks/results/phase3/baseline.png) · [闭环分支截图](../benchmarks/results/phase3/fork.png)

## 记录与复核

[回合日志](../rua/episode.py) 为每个控制步增加 scene 字段，保存七个关节角、夹指滑移量、障碍物及滑脱标志。桌面机器人姿态来自 world.devices，任务事件用 skill_id 关联。验证读取发出本步命令前的证据，三维画面显示命令执行后的状态。时间轴使用记录的步长，渲染帧率受设备性能影响。

[三维适配器](../web/review3d.js) 复用 Studio 的机械臂、夹爪、物体、区域、动态障碍和桌面机器人模型。它只绑定视角控制，不绑定物体拖动指令。仅还原桌面工作区，不重建相机图像、其他地形或完整四足运动。缺失关节数据的旧记录使用俯视图。核对仿真回合时还会检查关节、夹指和障碍记录，Microduck 姿态用于展示。

[桌面模拟器](../rua/embodiment.py) 的物理版本 2 按底面至支撑面的距离判断堆叠，避免物体从侧面经过时把高物体抬起。没有 physics_version 的历史回合沿用版本 1。这套桌面模型仍简化了侧面接触、摩擦和碰撞。

## 闭环边界

向 `POST /v1/episode/replay` 发送完整 episode，增加 `closed_loop: true` 和以下 disturbance 对象。省略 closed_loop 保留固定命令复核。

```json
{"tick":35,"obj_id":"blue_cube","x":0.16,"y":0.04}
```

[闭环对照](../rua/counterfactual.py) 只从日志提取推动、抓取和分区抓放的物理参数。新建本地仿真实例，重新编译技能，逐步比对干预前的命令、技能、阶段和桌面状态。随后注入一次物体移动，使用当前观测继续计算控制命令。移动夹持中的物体会触发滑脱。分支只执行到所选技能结束，再观察 10 步，后续技能不会自动执行。

- 仅支持完整仿真日志、已有终止证据和完整观察窗口的连续任务。干预步号上限 1200，步长范围 0.01 至 0.1 秒。前置动作无法重建、暂停、抢占、已有外部扰动、硬件来源或前缀不一致时拒绝对照。可以单独使用只读回放。
- 分支使用干预步的控制周期，最多执行 20 秒仿真时间且不超过 900 步。超时记为失败并停止分支。禁用远端规划、语音和真实设备控制。复核使用独立线程，与工作台共用主机计算资源。
- 推动重新定位最多两次，超过 38 厘米的剩余行程直接终止。目标暂时失踪时停止接触，超过 12 个控制步仍未恢复则失败。变向后预估下一步夹爪与旁物的接触，必要时提前撤离。最终仍使用原方向和距离验证。抓放支持重新定位、滑脱重抓和抓取搜索，重试耗尽会取消依赖任务。
- fixed_stable 在原终止步核对目标，stable 在闭环实际终止步核对。两者都要求连续 10 个记录步达标，闭环还要求任务报告成功并在最后复核原目标。闭环可消耗额外控制步，结果衡量恢复能力，不能用来推断同一时间预算下的优势。
- other_displacement_mm 比较干预前和最后一帧，排除任务物体及被直接移动的物体。零净位移仍可能存在瞬时接触。判定仅适用于桌面仿真。

## 回归流程

在已安装依赖的工作区执行以下命令，输出目录和文件须为新路径。浏览器检查另需 Playwright 和 Chrome。

```sh
export HF_HUB_OFFLINE=1
.venv-bench/bin/python -B -m pytest -q tests
.venv-bench/bin/python -B benchmarks/run_phase3.py --save /tmp/kinesis-paired.json
.venv-bench/bin/python -B benchmarks/check_inspector.py /tmp/kinesis-inspector
.venv-bench/bin/python -B benchmarks/run_phase2.py
.venv-bench/bin/python -B benchmarks/run_phase1.py --output /tmp/kinesis-push
.venv-bench/bin/python -B benchmarks/run_rua_agent_bench.py phase3 /tmp/kinesis-rua.json
```

[成对实验脚本](../benchmarks/run_phase3.py) 使用同一蓝块的预设扰动，覆盖 10、25、60 Hz 的下降与扫动、25 Hz 小幅位移、抓取前移位、夹持中滑脱、超出行程和接近点受阻。每个用例都先验证无扰动基线。报告保留原终止步、干预步、闭环终止步、验证证据和恢复原因。这些是确定性回归场景，不能外推为真实任务的总体成功率。

### 本轮本地结果

| 项目 | 结果 |
|---|---|
| [跨模块测试](../tests/test_phase3.py)及全量测试 | 203 项测试和 102 个子测试通过 |
| [成对扰动实验](../benchmarks/results/phase3/paired.json) | 13/13 符合预期。固定命令下 0/13 持续达标，闭环下 11/13 持续达标，另 2 项按预期终止。其他物体最终净位移均为 0 mm |
| [无遮挡与受阻回归](../benchmarks/results/phase3/push.json) | 19/19 符合预期 |
| [RUA 基准](../benchmarks/results/phase3/rua.json) | 18/18 通过 |
| [浏览器检查](../benchmarks/check_inspector.py) | Chrome 验证时间轴改变三维画面、分支切换、固定命令、导出、旧记录兼容与[手机宽度布局](../benchmarks/results/phase3/mobile.png) |

默认示例在第 86 步验证蓝块，闭环分支在第 153 步验证成功，多用 67 步，按 25 Hz 折合约 2.68 秒仿真时间。未接入实体机器人、外部视觉模型或云端规划服务。
