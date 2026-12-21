# Kinesis-JEPA v2 对比评测与专项训练报告

数据来源：[jepa_ablation_benchmark.json](results/jepa_ablation_benchmark.json)（Apple M3 Max MPS GPU + 真实 MuJoCo LIBERO 双视角环境，零物体 3D 真值坐标）。

## 1. 四模型受控消融核心对比

| 指标 | M0 · Kinesis Online Linear | M1 · Roll-JEPA (h=4×4 无EMA) | M2 · OpenSolved-JEPA (ZT-CTA) | **M3 · Kinesis-JEPA v2 (融合生产版)** |
| :--- | :---: | :---: | :---: | :---: |
| 参数量 / 训练耗时 | `0.36M` / `31.9s` | `2.84M` / `55.2s` | `4.53M` / `95.0s` | **`5.93M`** / `152.1s` |
| 16 步滚动余弦 `cos(t+16)` ↑ | `0.5625` | `0.9561` | `0.8837` | **`0.9751`** |
| 16 步相对 L2 漂移 ↓ | `1.5841` | `0.2698` | `0.4561` | **`0.1692`** |
| 有效秩 Effective Rank ↑ | `24.60` (固定随机QR) | `4.48` (低秩压缩) | `7.01` | **`19.87` (4.44× M1)** |
| 验证集动作块 MAE ↓ | `0.1243` | **`0.0966`** | `0.1050` | `0.0994` |
| Surprise ROC-AUC ↑ | `0.7517` (slip `0.5069`) | **`0.9756`** (slip `0.9907`) | `0.9601` (slip `0.9213`) | `0.9224` (tp `1.000`, slip `0.8447`) |
| 未见反义动词零样本辨别 ↑ | `0.0%` (`mut=+0.9579`) | `0.0%` (`mut=+0.9926`) | `16.7%` (`mut=+0.4292`) | **`50.0%` (`antisym=41.7%`, `mut=+0.2131`)** |
| **视觉+本体状态闭环 LIBERO SR ↑** | `0/8 (0.0%)` | `1/8 (12.5%)` | `0/8 (0.0%)` | **`2/8 (25.0%)` (2× M1)** |
| MPS 推理延迟 / 频率 | `1.29 ms` (`775 Hz`) | `3.00 ms` (`333 Hz`) | `7.61 ms` (`131 Hz`) | **`4.06 ms` (`246 Hz`)** |

## 2. 复现命令

```bash
# 1) 采集双视角 MuJoCo LIBERO + 双向动词数据集
.venv-bench/bin/python jepa_lab/dataset.py

# 2) 运行四模型同数据消融训练与视觉+本体状态闭环评测
.venv-bench/bin/python jepa_lab/train_and_eval.py

# 3) 启动 Kinesis Studio（自动热加载 Kinesis-JEPA v2 到 MPS）
python3 server.py --host 127.0.0.1 --port 8790
```

访问 `http://127.0.0.1:8790/#benchmarks` 查看 JEPA 四方消融对比面板并实时运行 ZT-CTA 切空间探针。


