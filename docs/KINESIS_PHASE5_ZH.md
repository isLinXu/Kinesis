# Kinesis 第五阶段 · 相机标定、只读验收与视觉闭环

本轮没有相机、实拍标定图或实体机器人。闭环动作仅在进程内模型和本机 UDP 模拟桥上执行。工作台可以计算视觉修正量，不能通过这项功能授权真机。现场验收仍未进行。

## 无设备复现

在仓库根目录使用项目 Python 环境。测试依赖含 ArUco 的 OpenCV，浏览器回归另需 Playwright 和 Chrome。输出路径需尚未创建。

```bash
.venv-bench/bin/python -B -m pytest -q tests
.venv-bench/bin/python -B benchmarks/run_phase5.py --loopback --save /tmp/kinesis-camera-run.json
.venv-bench/bin/python -B benchmarks/check_transfer.py
.venv-bench/bin/python -B benchmarks/run_phase4.py --save /tmp/kinesis-goals.json
.venv-bench/bin/python -B benchmarks/check_mission_ui.py /tmp/kinesis-mission-ui
```

[场景生成器](../benchmarks/phase5_fixture.py)按已知镜头参数渲染带畸变的棋盘格和 ArUco 图像。[测试程序](../benchmarks/run_phase5.py)从 JPEG 估计目标和工具位置，每步更新模拟机械臂，再生成下一帧。默认只运行进程内测试。加上 `--loopback` 会创建本机临时端口并核对模拟桥会话，不能指定远程地址。这里的帧时刻和机器人反馈配对由测试程序提供，未测量真实曝光延迟。

[原始标定和逐帧结果](../benchmarks/results/phase5/loop.json)中，14 张合成图拟合 RMS 为 0.085 px。另 4 张只估计棋盘位姿，最差单图 RMS 为 0.084 px。像素重投影误差不能用来保证现场定位精度。

| 场景 | 执行环境 | 结果 |
|---|---|---|
| 静止目标 | 进程内 | 38 个样本，末帧平面误差 2.442 mm |
| 目标累计移位 12 mm | 进程内、UDP | 各重新定位 1 次，42 个样本，末帧误差 1.896 mm |
| 遮挡目标 | 进程内、UDP | 缺少目标证据，阻断并确认模拟停机 |
| 工具标记偏移 14 mm | 进程内 | 视觉与反馈偏差超过 5 mm，阻断 |
| 独立参考点偏移 18 mm | 进程内 | 参考校验失败，当前观测失效，阻断 |
| 执行器卡住 | 进程内 | 连续 12 次无进展，阻断 |

8 个场景结束时模拟控制器均确认停止。曲线末点对应最后一次有效观测。阻断后的当前建议 `suggested_xy` 为零，历史修正量仅用于复盘。[五目标回归](../benchmarks/results/phase5/goals.json)在 464 步完成。运行 `.venv-bench/bin/python -B server.py --host 127.0.0.1 --port 8790`，打开[任务与迁移](http://127.0.0.1:8790/mission.html)可切换两条 UDP 记录并逐帧查看。[桌面截图](../benchmarks/results/phase5/desktop.png)和[手机宽度截图](../benchmarks/results/phase5/mobile.png)使用合成相机。

## 有相机后如何标定

1. 以 100% 比例横向打印[标定板](../web/checkerboard.svg)，实测方格边长 25 mm，内角点 9 × 6。固定镜头、对焦和分辨率。在 Studio 选择后端外部相机，记录工作台显示的设备标识。OpenCV 编号可能随插拔变化，RealSense 使用序列号。切换设备、变焦或改变裁切后重新核对。
2. 使用「保存当前帧」或导出原分辨率图片。将至少 10 张不同位姿的图放入 `captures/fit/`，另拍至少 3 张放入 `captures/test/`。棋盘完整可见，覆盖中心和边缘，改变距离和倾角。[标定器](../rua/calibration.py)拒绝重复视图、混合分辨率和缺角图片。拟合角点凸包至少覆盖 20% 图像，法向跨度至少 12°，拟合 RMS ≤ 0.65 px，每张留出图 RMS ≤ 1 px。
3. 打印[标记](../web/markers.svg)。按桌面坐标系实测 ID 0–3 的平面中心及独立校验点 4。标记 10–14 依次对应蓝块、红杯、绿瓶、黄杯和苹果。15 固定在工具上。记录目标标记中心离桌高度及固定腕姿下从工具中心点 TCP 指向标记 15 的三维偏移，单位均为米，方向按桌面坐标轴。确保参考点不被遮挡。
4. 将测量写入 `rig.json`。以下数值仅展示模拟数据格式，现场需全部替换。

```json
{
  "anchors": [[-0.45,0.26],[0.45,0.26],[0.45,-0.26],[-0.45,-0.26],[0.21,0.09]],
  "heights": {"blue_cube": 0.06},
  "tool_offset": [-0.12,-0.06,0.0]
}
```

```bash
.venv-bench/bin/python -B tools/calibrate_camera.py captures --device opencv:0 --rig rig.json --output station.json
```

5. 将命令中的设备标识改为现场值。通过「导入标定 JSON」载入 station.json。省略 `--rig` 时只生成内参文件，无法开始工具验收。未指定高度的物体按桌面平面投影。设备标识和图像尺寸必须匹配。文件来源由操作者声明，需另存原始照片及测量记录。导入只在当前运行时有效。

## 现场受控验收清单 · 全部待验证

- 先由现场负责人核实设备型号、工作区隔离、急停和使能装置，记录测试人、日期、结果和适用的设备规程。FR3 可查阅 [Franka Research 3 硬件手册 §8.2](https://franka.de/hubfs/Hardware%20Manual%20Franka%20Research%203_Arm%20v2.1_R02210_1.3_EN.pdf?hsLang=en#page=81)。模拟桥停止回执无法验证硬件安全功能。
- 先独立核对相机。检查多个已知位置和高度的偏差，再核对桌面系与机器人反馈的轴向、单位、原点和时间关系。这里使用后端读帧时间，无法直接获得曝光时刻。仅支持固定腕姿和已知标记高度，未覆盖自由姿态手眼标定、深度估计、接触或抓取。
- 仅在现场允许并独立限制运动的条件下使用已同步的空闲 Franka 桥。桥的 physical_declared 为自报身份。选择有高度配置的目标，点击「开始只读观测」，保存导出记录。只读指该观测模块没有派发接口。已连接的运行时仍可能发送原有探测或控制包。「结束观测」只结束记录，不能用作停机。第四阶段的参考丢失保护仍需单独启用。
- [观测器](../rua/acceptance.py)先核对 10 帧静止数据。帧龄上限 150 ms，配对间隔上限 60 ms，反馈序号须递增。工具偏差上限 5 mm，独立参考误差上限 4 mm。超时 250 ms、会话变化、目标消失或越界时阻断。目标可见但暂不稳定时仅允许两次重新定位，每次最多等待 4 帧，期间修正量为零。
- 仅模拟闭环执行固定 Z 的 XY 修正，单步名义上限 2 mm，速度预算 40 mm/s。连续 5 帧视觉误差 ≤ 3 mm 且 TCP 到目标平面距离 ≤ 5 mm 才记为对齐。这些是开发判据，需现场重新评估。记录实际误差和失效现象后再评审是否开发真机动作通道。
- `POST /v1/transfer/observe` 接受 `{"action":"start","target":"blue_cube"}` 或 `{"action":"stop"}`。通过 `GET /v1/transfer/observe` 获取完整记录。每轮开始前导出上一次结果。所有报告均保持 `motion_authorized=false` 和 `physical_acceptance=false`。
