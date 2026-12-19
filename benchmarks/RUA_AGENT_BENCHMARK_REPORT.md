# Kinesis RUA v2 — Agent Intelligence Benchmark & Optimization Report

Evaluated via `benchmarks/run_rua_agent_bench.py` (18 hard end-to-end Robot-Using Agent scenarios across 6 core RUA pillars, zero external API keys required).

## Summary Results (Before vs After)

| RUA Dimension | Cases | Baseline (Before) | **Kinesis RUA v2 (After)** | Gain |
|---|---:|---:|---:|---:|
| **1. Semantic / Spatial / Property / Negation Grounding** (`G1–G4`) | 4 | 0/4 (0.0% · 31.2%) | **4/4 (100.0% · 100.0%)** | **+100.0 pp** |
| **2. Cross-Embodiment & Multi-Terrain Orchestration** (`C1–C3`) | 3 | 0/3 (0.0% · 44.4%) | **3/3 (100.0% · 100.0%)** | **+100.0 pp** |
| **3. Pre-Condition Repair & Honest Post-Condition Verification** (`V1–V3`) | 3 | 0/3 (0.0% · 16.7%) | **3/3 (100.0% · 100.0%)** | **+100.0 pp** |
| **4. Stacked Physical Chaos Self-Healing Recovery** (`R1–R3`) | 3 | 2/3 (66.7% · 78.3%) | **3/3 (100.0% · 100.0%)** | **+33.3 pp** |
| **5. JEPA Pre-Execution Safety Gate & Fragile Velocity Damping** (`S1–S2`) | 2 | 0/2 (0.0% · 20.0%) | **2/2 (100.0% · 100.0%)** | **+100.0 pp** |
| **6. Active Memory Lesson Learning & Full-Duplex Continuity** (`M1–M3`) | 3 | 1/3 (33.3% · 33.3%) | **3/3 (100.0% · 100.0%)** | **+66.7 pp** |
| **OVERALL** | **18** | **3/18 (16.7% SR · 38.0% Score)** | **18/18 (100.0% SR · 100.0% Score)** | **+83.3 pp SR / +62.0 pp Score** |

## Key Control & Safety Telemetry Improvements

- **Pre-Condition Fragile Setdown Height (`V1`)**: `0.206 m` (mid-air drop) → **`0.087 m`** (table-level gentle release)
- **Obstacle Nudge Safety Clearance (`S1`)**: `-0.028 m` (collision) → **`+0.050 m`** (blocked in `3.7 ms` by JEPA Safety Gate, 0 warnings)
- **Fragile vs. Rigid Carry Velocity Ratio (`S2`)**: `0.508 / 0.504 m/s (1.01×)` → **`0.348 / 0.508 m/s (0.68×)`**
- **JEPA CEM Convergence & Placement Precision**: `348 steps (13.96 s)` → **`237 steps (9.52 s, -31.8%)`**; Coaster B drop error `14.0 mm` → **`2.9 mm`**
- **Full Regression Verification (`tests/verify_rua.py`)**: **8/8 suites PASS** (100% backward-compatible with all 4 hardware channels, 6 terrains, and 5 local real models)

## Reproducing

```bash
python3 benchmarks/run_rua_agent_bench.py optimized benchmarks/rua_agent_bench_optimized.json
python3 tests/verify_rua.py
```
