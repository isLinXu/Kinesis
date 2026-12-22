# JEPA v4.0 三策略配对评测

[已完成的 ContactServo 与 Adaptive 对照](JEPA_V40_DIAGNOSTICS.md) · [240 组双策略记录](results/v40/paired_diagnostics.csv) · [补跑协议](results/v40_paired/manifest.json)

## 当前范围

v4.0 原实验已完成 960 个回合。40 项任务各有六个新起点，流编号为 410–415。ContactServo 和 Adaptive 各运行 240 个常规回合，其余 480 个回合用于流 410 的消融和扰动。FusionServo 在这批起点上的评测尚未完成。本次提交只发布其补跑协议和工具，不提供三策略排名。

## 复现与续跑

按[实验配置](../ARCHITECTURE.md#jepa-v40-contact-dynamics-and-residual-skill-optimization)准备本地模型、训练缓存、环境和原实验文件。补跑沿用已提交的清单。运行器检查控制器、权重、起点文件及协议摘要，逐回合保存结果。已有文件会跳过。以下命令在仓库根目录串行执行。

```sh
for shard in 0 1
do
    VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=glfw \
        .venv-bench/bin/python -m benchmarks.paired_v40 "$shard" || break
done
python3 -m benchmarks.summarize_paired_v40 &&
    python3 -m benchmarks.report_paired_v40 --pages
```

只有在新的独立输出目录中首次封存协议时才运行 `.venv-bench/bin/python -m benchmarks.paired_v40 seal`。现有清单采用排他创建。

汇总器要求 240 组三方记录齐全。每组核对指令、种子、物理初态、落稳状态、双视角首帧和运行平台。首次达成后开爪保持五步再上撤五步，十步均达标才计持续成功。逐任务置换检验同时交换同一任务的六个起点。报告还会单独比较两种策略都首次达成的起点，帮助定位释放后失去成功的情况。
