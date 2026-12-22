# Kinesis 第二十五阶段 · 多尺度视觉、真实 RGB-D 与少样本适配

## 交付范围

本阶段分开验证三件事。真实 RGB-D 任务评估缺失深度和表面法线，xArm 示范评估未来 0.2 秒的工具系六自由度变化，两套仿真环境评估控制和恢复。真实相机数据与机器人示范来自不同记录，不存在同一时刻配对的 RGB-D、机器人状态与动作标签。新网络只用于离线预测。仿真控制沿用已有控制器并扩展恢复逻辑，未给硬件桥授予运动权限。

## 可训练的多尺度网络

[网络与离线推理](../rua/pyramid.py) · [训练器](../benchmarks/train_phase25.py) · [实验设计](../benchmarks/plan25.json)

两个相机共享 96×96 RGB 输入的卷积编码器，输出 24×24、12×12 和 6×6 特征。运动分支将每层汇聚到 3×3，再融合双相机特征、英文指令和上一时点到当前时点的工具系速度。深度分支将三层特征对齐到 24×24 网格，融合可见点的 XYZ 与有效掩码，预测局部平均深度的残差和单位法线。两项损失共同更新同一编码器。机器人帧不拼接伪造深度。

运动对照组与联合组均从头训练三个种子。每个模型更新 300 次，每批 32 个机器人样本，联合组另取 12 对 RGB-D。配对复用初始化、优化器和机器人样本顺序。联合组计算量更高。运动标签采用上一阶段工具坐标系约定，平移按 0.04 m、旋转按 0.15 rad 归一化。未来位姿只参与监督。不同来源的位姿、单位和欧拉角约定仍需实机核实。

### 真实深度的训练和独立测试

[同步与反投影](../benchmarks/rgbd_phase25.py) · [训练记录](../benchmarks/results/phase25/joint.json) · [独立评估](../benchmarks/results/phase25/depth.json)

使用 [TUM RGB-D Benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download) 的 Freiburg 1 desk 训练，plant 仅用于最终评分。按 [TUM 数据格式与相机参数](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats) 读取已配准的 16 位深度，除以 5,000 换算为米，零值无效。按时间差从小到大做一对一关联，最大偏差 20 ms。用 Freiburg 1 RGB 内参和畸变参数计算采样射线，保留 0.25 到 5 m 内的测量。desk 获得 573 对图像。原始视频、深度压缩包及缓存不随代码补丁分发。

以固定随机数遮住约一半有效深度，只在被遮住的位置计分。法线标签由原始深度邻域叉积估计，排除边界和深度跳变，不是独立标注的精密法线。对照包括局部 5×5 可见值均值、恒灰 RGB、错配图像和移除全部三维输入。后两类属于推理消融，没有重新训练。

plant 共 1,126 对 RGB-D，评估 240,100 个遮蔽点。以下统计保留全部被遮住的有效深度，不因预测误差大而排除样本。

| 输入 | 平均绝对深度误差 mm | 中位数 mm | P95 mm |
|---|---:|---:|---:|
| 只用局部均值 | 217.73 | 107.93 | 786.62 |
| 联合网络 | 207.92 | 105.07 | 751.56 |
| 恒灰图像 | 213.01 | 109.56 | 763.10 |
| 错配图像 | 219.14 | 118.71 | 768.91 |
| 只用 RGB | 1172.45 | 1094.21 | 2610.15 |

联合网络降低了约 4.51% 的平均深度误差。73,476 个法线有效点的平均方向误差为 33.89°。目前不宜将预测深度直接用于精密抓取。

查看初次评分后，增加保守的补点条件。5×5 邻域中至少有 6 个实测值，深度跨度不超过 80 mm，模型与局部均值之差不超过 40 mm。只有 3,514 个遮蔽点满足条件，覆盖率 1.46%。这些点上局部均值平均误差 21.15 mm，网络 25.75 mm，因此接口在通过条件时用局部均值补点，网络结果只在 candidate_depth_m 中保留。此决策用到了 plant 结果，仍需第三个独立场景确认。

`RegisteredSurface.reconstruct(rgb,depth_m,rays)` 接收 96×96 RGB、24×24 米制深度和同网格、第三分量为 1 的标定射线。预测只填补邻域有测量支持的孔洞，保留实测值，输出 observed 与 filled 掩码。全失明拒绝重建。其他相机应提供自己的射线，不能直接使用 Freiburg 内参。

## 未见来源的少样本适配

[原始双视角采集](../benchmarks/collect_phase25.py) · [运动对照](../benchmarks/results/phase25/motion_only.json) · [联合组](../benchmarks/results/phase25/adaptation.json) · [独立复算与消融](../benchmarks/results/phase25/audit.json)

基础模型只用 DROID、Austin BUDS、TACO 的各 3,072 个训练窗口。UTokyo xArm 在本阶段基础训练中完全留出。第二十四阶段曾使用 xArm，本阶段只复用原片摘要和先前切分，不加载先前模型或目标域训练统计。适配已知 xArm 的状态布局与采样率，不能据此声称支持任意未知接口。

冻结编码器，以支持回合的特征拟合带正则化的六维残差线性层。0、1、5、10、20 个示范为嵌套的完整训练回合。以下为相同 10 个 xArm 测试回合、735 个有效时点上的三模型均值预测，平移单位 mm，旋转为 SO(3) 测地误差，单位度。

| 示范回合 | 有效支持帧 | 仅运动平移 | 联合平移 | 仅运动旋转 | 联合旋转 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 32.82 | 32.21 | 3.533 | 3.497 |
| 1 | 65 | 24.44 | 24.32 | 2.985 | 2.959 |
| 5 | 365 | 23.51 | 23.39 | 2.830 | 2.812 |
| 10 | 723 | 23.32 | 23.22 | 2.822 | 2.804 |
| 20 | 1,388 | 23.29 | 23.18 | 2.801 | 2.782 |

联合组从零到一个示范的平移误差下降约 24.5%。20 回合下，联合监督相对相同示范的仅运动组减少约 0.11 mm 和 0.019°，增量较小。静止预测为 34.06 mm 和 3.484°，零样本旋转仍略差于静止。联合组 20 回合表现也未达到上一阶段已充分使用目标数据的融合策略。保留原有策略。

另抽取十组支持回合。联合组的 20 回合平移误差均值 23.20 mm，组间标准差 0.07 mm，旋转均值 2.786°。复算逐一检查 100 个首尾时点及全部适配矩阵。固定 20 回合时去掉图像后平移误差增至 23.56 mm，去掉近期速度后增至 33.34 mm，去掉文字或最高层特征反而分别为 23.16 和 23.09 mm。当前预测很依赖本体信息，尚不能确认语言及每个尺度的独立增益。

`FewShot(shots).predict(frames,text,state,previous)` 接收两张 96×96 RGB、英文指令、当前和前一个 xArm 八维状态。每个回合第一帧令 previous 为 None，输出未来工具系位移与旋转向量。此接口没有原生关节或夹爪命令。

## 两套环境中的闭环恢复

[陌生布局控制器](../rua/shift_task.py) · [场景与几何](../benchmarks/results/phase25/scenes.json) · [操作回合](../benchmarks/results/phase25/operations.json)

MuJoCo Panda 版本 20 打乱三件物体的位置，使用桥式、横肋、交叉和偏置底座，降低亮度并量化深度。顶面仍为已知矩形，滚转和俯仰各在 ±12° 内，偏航在 ±180° 内。独立验证器在执行前封存按真实位置计算的参考身份，控制器仍用相机判断。256 个场景中 768 个物体的中心定位、夹爪方向和法线误差 P95 分别为 0.98 mm、2.11° 和 2.87°。

连续遮挡覆盖三视角和五视角两轮扫描，暂停期间不推进控制步。最后一次有界重试仍无法定位时停止。64 个两步场景共 18,696 步，40 个成功完成，24 个因完全遮挡、持续失明或卡爪而按预期停止。所有回合重演并核对模型摘要、目标、动作和恢复事件。

[外部 Fetch 测试器](../benchmarks/fetch_phase25.py) · [顶部相机记录](../benchmarks/results/phase25/overhead.json) · [双视角记录](../benchmarks/results/phase25/fetch.json)

在 Gymnasium-Robotics FetchPickAndPlace-v4 中复用已有 Kinesis JEPA MPC 适配器。该环境独立于模型训练数据和 Panda 场景生成器，物理引擎同为 MuJoCo。深度射线生成点云，假设台面高度与立方体尺寸已知。策略只使用末端、手指开度、初始或重扫得到的物体位置及任务目标。搬运时以末端估计物体位置。成功标志和真实物体位置仅用于计分。Fetch 接口是三维平移加夹爪，不验证任意腕部旋转。

顶部视角因遮挡在 128 个开发种子中只有 20 个正常回合成功。改用双斜视角和包围框中点定位后，保留同一开发组并另加 128 个未参与调试的种子。每个种子跑四组，结束时要求最后五步连续满足环境成功条件。闭爪后检测开度异常，撤回四步并重扫，最多一次。注入器只改变首次闭爪命令，控制器不读取注入标志。

| 条件 | 开发组 | 后加独立组 |
|---|---:|---:|
| 正常 | 128/128 | 128/128 |
| 正常且开启恢复 | 128/128 | 128/128 |
| 首次漏抓且关闭恢复 | 18/128 | 11/128 |
| 首次漏抓且开启恢复 | 128/128 | 128/128 |

结果只适用于当前任务、已知几何和模拟传感器，尚未覆盖任意物体、开放语义或真实机器人部署。

## 工作台与复现

使用项目已有的 Python 3.12 环境，执行 `.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790 --physics mujoco`。在[工作台](http://127.0.0.1:8790/mission.html)选择「陌生布局 · 连续补扫」，场景 252001，选择「转动、遮挡与漏抓」。也可向 `POST /v1/vision/pick` 发送以下内容。

```json
{"shift":true,"action":"run","seed":252001,"prompt":"把红色放到右区；检查绿色；把蓝色放到左区","fault":"combo"}
```

[工作台截图](../benchmarks/results/phase25/ui/pick.png) · [390 像素窄屏](../benchmarks/results/phase25/ui/mobile.png) · [三维复核](../benchmarks/results/phase25/ui/review.png) · [版本 20 回合](../benchmarks/results/phase25/ui/visual.json)

第一条命令只用 Python 标准库验证交付物。重训还需第 21 阶段遥测和原始 LeRobot 缓存、PyAV、PyArrow、PyTorch、SciPy、OpenCV、MuJoCo、Gymnasium-Robotics、Chrome 与 Playwright。在项目根目录的独立副本内运行，所有新文件写到临时目录。

```bash
set -e
P=.venv-bench/bin/python
python3 -B benchmarks/check_phase25.py benchmarks/results/phase25
HF_HUB_OFFLINE=1 "$P" -B -m pytest -q tests
SRC=benchmarks/results/trajectories/phase21
WORK=$(mktemp -d)
CACHE="$WORK/cache"
OUT="$WORK/candidate"
"$P" -B benchmarks/collect_phase25.py "$HOME/.cache/huggingface/hub" "$SRC" "$CACHE"
for scene in desk plant; do
  curl -fL --retry 2 "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_$scene.tgz" -o "$WORK/$scene.tgz"
  gzip -t "$WORK/$scene.tgz"
  "$P" -B benchmarks/rgbd_phase25.py "$WORK/$scene.tgz" "$scene" "$CACHE"
done
for arm in motion joint; do
  "$P" -B benchmarks/train_phase25.py "$CACHE" "$OUT" "$arm"
  "$P" -B benchmarks/adapt_phase25.py "$SRC" "$CACHE" "$OUT" "$arm"
done
cp "$CACHE/index.json" "$OUT/robots.json"
"$P" -B benchmarks/audit_phase25.py "$SRC" "$CACHE" "$OUT"
"$P" -B benchmarks/evaluate_depth25.py "$CACHE" "$OUT"
"$P" -B benchmarks/run_phase25.py "$OUT"
"$P" -B benchmarks/fetch_phase25.py "$OUT/overhead.json" --overhead
"$P" -B benchmarks/fetch_phase25.py "$OUT/fetch.json"
"$P" -B benchmarks/check_phase8_ui.py "$OUT/ui" --shift --seed 252001
python3 -B benchmarks/check_phase25.py "$OUT"
```

仿真与网页从当前工作副本读取第二十三、二十四阶段的策略和点云复核器。新视觉策略可显式指定候选目录，例如 `FewShot(5, root=Path(directory))`。本次训练、适配和外部评测分别重复执行，模型、适配参数、训练记录与 Fetch 结果在当前环境下逐字节一致。

本轮在隔离副本中分批验证，原有 409 项测试和 97 个子测试通过。第二十五阶段新增 21 项。第十九至二十五阶段联合测试 103 项，已包含在前述计数中。Chrome 验证完成三项连续操作，发生两次补扫、一次重试，点云复核八次，下载回合后通过三维复核。
