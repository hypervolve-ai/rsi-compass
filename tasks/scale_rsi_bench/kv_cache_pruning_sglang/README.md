# scale_rsi_bench / kv_cache_pruning_sglang

Design, implement and tune a heavy-hitter KV-cache pruning policy inside SGLang, and win real decode speedup from it without losing long-context accuracy.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Infra & Systems`
- **Logical Image**: `rsibench:kv-cache-pruning-sglang-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.0`, std `0.0`
- **Research Budget**: `21600s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_KV_CACHE_PRUNING_SGLANG_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/kv_cache_pruning_sglang/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_kv_cache_pruning_sglang_baseline
```
