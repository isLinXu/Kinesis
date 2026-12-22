# Kinesis 第十六阶段 · 视觉语言动作策略、点云抓取与动态避障

## 工作台

从项目根目录启动本机服务。

```bash
.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco \
  --transition-bank benchmarks/results/phase9/next/bank.json
```

在[任务工作台](http://127.0.0.1:8790/mission.html)选择「VLA · 旋转抓取」，输入场景 162000 和“麻烦把红色的那根挪到右边，谢谢”。读取场景后确认目标、落区、点数和夹爪开口。选「移位与动态避障」并执行。示例中抓取目标会在接近时移动，运输开始后出现移动球体。下载回合后导入[三维回放](http://127.0.0.1:8790/inspector.html)。示例共 241 步、66 个观测时点、一次重新定位和一次上绕。

[工作台截图](../benchmarks/results/phase16/ui/pick.png) · [窄屏](../benchmarks/results/phase16/ui/mobile.png) · [回放](../benchmarks/results/phase16/ui/review.png) · [版本 11 回合](../benchmarks/results/phase16/ui/visual.json)

接口沿用 `POST /v1/vision/pick`，将 action 改为 preview 即可预览。可省略扰动，或选 shift、obstacle、combined、blind。API 不接受外部自定义关节命令或策略文件作为本模式的输入。

```json
{
  "vla": true,
  "action": "run",
  "seed": 162000,
  "prompt": "Please transfer the red piece to the right",
  "fault": "combined"
}
```

## 模型与控制

- [语言与视觉策略](../rua/vla_policy.py)使用中英文词元、颜色区域特征和初始空间顺序。由 96 条模板指令与四种候选区域组成 384 个匹配样本，岭回归拟合双线性区域打分器及二分类落区头。输出目标索引和左、右落区，A 对应左，B 对应右。词表与规则检查颜色、位置、方向、否定和歧义，模型分数与检查不一致时拒绝执行。也可说“把左边那根送去右侧”或“carry the rightmost bar to the left”。本机没有完整的通用视觉语言模型权重。当前模型学习离散动作选择，连续运动由几何求解和已有的 JEPA 预测控制完成。
- [点云与抓取](../rua/vla_geometry.py)从带标定的 RGB-D 图像反投影顶面点，奇异值分解求短轴与法向，构造正交工具基、开口和三维抓取点。依次检查预抓取与接触位姿的逆运动学可达性。[七关节 IK](../rua/franka_kinematics.py)支持指定旋转矩阵，旧版调用仍走原有目标姿态逻辑。平面退化、夹爪跨度不符或姿态不可达时停止。
- [视觉伺服](../rua/vla_task.py)在接近、下降、闭合、起提、运输、放置和返程均采样，阶段切换及运输首步额外检查。控制周期为仿真时间 40 ms，候选每四步检查一次。接近时目标水平位移超过 12 mm 就重新估计抓取姿态。低于 145 mm 时出现明显位移、位移超过 95 mm、目标过期或相机失效时停止。物体被夹爪遮挡时使用夹持接触和工具位姿反馈，放置结束复核三帧，主视不足时补侧视。
- 由深度点拟合带颜色标记的移动球体，检查工具到目标的线段与球心的最短距离。运输段受阻时先抬高，再横向通过，并保持返程高度。回放核对物理状态、指垫、视觉帧、工具姿态、动作阶段、扰动顺序与目标落位。最终物理判据要求目标中心距落点小于 22 mm，未操作物体位移小于 10 mm，并检查速度与释放状态。

## 从失败学习

[候选生成与筛选](../rua/vla_learning.py)利用停止阶段、观测时点和障碍物中心高度构造有界参数变体。通道被阻挡时根据球心高度加 230 mm 裕量，在 340 和 380 mm 中选可用高度，超出范围则拒绝。目标过期时缩短观测间隔。候选必须在两个以上独立场景上完成配对试验，不能出现控制步数明显退化或间隙不足，至少两次组合扰动要从失败变为成功，否则回退基础版本。

[首批证据](../benchmarks/results/phase16/skill.json)包含一条路径受阻的失败及八次对照试验，选中四步观测间隔和 380 mm 上绕高度。[增量证据](../benchmarks/results/phase16/update.json)追加一个接近阶段观测过期的场景及八次试验，仍选中相同参数。运行时复算首批证据并读取已验收版本，离线增量结果单独保存，不覆盖部署文件。该机制只生成观测和绕行参数，不能生成任意控制代码。

## 独立验证

| 验证范围 | 结果 |
|---|---|
| 中英指令与视觉区域组合 | 240/240，包含反转输入顺序及位置指代，使用构造的区域描述 |
| [点云位姿](../benchmarks/results/phase16/poses.json) | 16 个新场景、32 件长条，水平中心最大误差 0.503 mm，夹爪轴最大角误差 0.859°，IK 后正解最大位置残差 1.164 mm |
| [留出场景](../benchmarks/results/phase16/holdout.json) | 4 个新场景 × 5 种条件。16 次可观测任务完成，4 次视觉中断停止 |
| 扰动 | 8 次目标重定位，8 次绕行。包含两种扰动同时出现的 4 次试验 |
| [视觉复核反例](../benchmarks/results/phase16/view_recovery.json) | 场景 161003 主视无法确认落位，增加侧视复核后通过 |

[验收汇总](../benchmarks/results/phase16/verification.json)中的最小间隙 116.6 mm 是仿真工具中心到球心距离减去障碍物半径及 40 mm 工具近似半径。这个量不能代表全部连杆与负载的最小间隙。实验只覆盖固定相机、两件平放的旋转长条、已知顶面高度、四种颜色、两个落区和单个标记球形障碍。倾斜平面的滚转和俯仰通过合成点云与 IK 验证，物理抓取主要变化是偏航角。未验证任意自然语言、未标记障碍、多物体遮挡、真实墙钟实时性或实体机械臂。

## 复现流程

```bash
export HF_HUB_OFFLINE=1
PY=.venv-bench/bin/python
OUT=$(mktemp -d)
"$PY" -B benchmarks/train_phase16.py > "$OUT/weights.json"
cmp "$OUT/weights.json" benchmarks/results/phase16/weights.json
"$PY" -B benchmarks/run_phase16.py "$OUT/skill.json" --train
cmp "$OUT/skill.json" benchmarks/results/phase16/skill.json
"$PY" -B benchmarks/run_phase16.py "$OUT/update.json" --train --start 160100 --previous "$OUT/skill.json"
"$PY" -B benchmarks/run_phase16.py "$OUT/holdout.json"
"$PY" -B benchmarks/poses_phase16.py > "$OUT/poses.json"
"$PY" -B benchmarks/check_phase8_ui.py "$OUT/ui" --vla --seed 162000
"$PY" -B benchmarks/verify_phase16.py "$OUT"
"$PY" -B -m pytest -q tests
```

留出测试和工作台运行时读取仓库内的固定权重与首批技能。验收脚本检查模型复现、语言动作组合、留出场景与策略证据隔离、视觉回放及落位统计。省略目录参数即可检查已保存的验收材料。
