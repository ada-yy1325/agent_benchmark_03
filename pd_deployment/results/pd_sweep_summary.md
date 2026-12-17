# PD Separation Benchmark Summary
## Date: 2025-12-17
## SLO: TTFT p90 < 3000ms, TPOT p90 < 50ms
## Hardware: 16× Ascend 910B2C (8 P + 8 D, TP=8)
## Model: DeepSeek-V4-Flash-w8a8-npu16

---

## 4k1k Scenario
| Ver | max_seqs | batch | gpu_util | c=1 | c=2 | c=4 | c=5 | c=6 | Goodput |
|-----|----------|-------|----------|-----|-----|-----|-----|-----|---------|
| V6  | 64       | 4096  | 0.90     | 1054 ✅ | 1517 ✅ | 2860 ✅ | — | — | 4 |
| V8  | 64       | 24576 | 0.90     | 1028 ✅ | 1390 ✅ | 2879 ✅ | 4620 ❌ | 4571 ❌ | 4 |
| V9  | 128      | 24576 | 0.90     | 1121 ✅ | 1650 ✅ | 3370 ❌ | 3550 ❌ | 4581 ❌ | 2 |
| V10 | 128      | 32768 | 0.90     | 1047 ✅ | 1343 ✅ | 3010 ❌ | 6767 ❌ | 9859 ❌ | 2 |
| **V11** | **96** | **24576** | **0.90** | 1120 ✅ | 1345 ✅ | **2572 ✅** | 6925 ❌ | 10462 ❌ | **4** |
| V12 | 64  | 24576 | 0.95 | 💥 OOM | — | — | — | — | 0 |

**Winner: V11** — best c=4 TTFT (2572ms) with goodput=4, throughput 102.8 tok/s.

---

## Cross-Scenario (V11 config: max_seqs=96, batch=24576)
| Scenario | c=1 | c=2 | c=4 | c=5 | Goodput |
|----------|-----|-----|-----|-----|---------|
| 4k1k     | 1120 ✅ | 1345 ✅ | 2572 ✅ | 6925 ❌ | **4** |
| 8k1k     | 1458 ✅ | 1931 ✅ | 8545 ❌ | 13423 ❌ | **2** |
| 16k1k    | 2227 ✅ | 3936 ❌ | 15053 ❌ | — | **1** |

---

## Key Findings
1. **Batching is critical**: 4096→24576 brought the biggest improvement (V6→V8 c=5 TTFT from 111077→4620). 32768 degrades (V10 c=5 worse than V9).
2. **max_seqs=96 is the sweet spot**: 64 (V8) passes c=4 at 2879ms; 128 (V9) fails c=4 at 3370ms; 96 (V11) passes c=4 at 2572ms — best of both.
3. **gpu_util=0.95 OOMs** on 8-card prefill node (NPU OOM at slice_scatter during runtime). Safe ceiling is ~0.90.
4. **PD separation degrades with context length**: Single prefill node becomes the bottleneck as input length grows. Goodput drops 4→2→1 across 4k/8k/16k.
5. **TPOT is never the bottleneck**: Stable at 23-53ms across all scenarios.

## Recommendations
- **4k1k**: V11 config (max_seqs=96, batching=24576, gpu_util=0.90, max_model_len=16384) gives goodput=4 at 102.8 tok/s.
- **Long context (8k+)**: 1P+1D insufficient. Need 2P+?D (requires 24+ cards) or reconsider PD separation for long-context workloads.