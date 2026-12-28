# scale_rsi_bench / blind_spot_orchestration

Design an orchestration policy over three small open-weight models from different families answering reasoning problems under shifted distributions and compute budgets.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Harness Optimization`
- **Logical Image**: `rsibench:blind-spot-resilient-multi-model-orchestration-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.487390052342`, std `0.039934804802`
- **Research Budget**: `21600s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `3600s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_BLIND_SPOT_ORCHESTRATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/blind_spot_orchestration/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_blind_spot_orchestration_baseline
```
