# scale_rsi_bench / adaptive_latent_reasoning

Improve looped-Transformer reasoning accuracy and inference efficiency across predefined compute budgets.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Architecture`
- **Logical Image**: `rsibench:adaptive-latent-reasoning-claude-v2`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `73.4553656995`, std `0.0`
- **Research Budget**: `5400s` (1 GPU, 4 CPU, 16384 MiB RAM)
- **Verifier Budget**: `120s` (0 GPU, 4 CPU, 4096 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `user:agent`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_ADAPTIVE_LATENT_REASONING_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/adaptive_latent_reasoning/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_adaptive_latent_reasoning_baseline
```
