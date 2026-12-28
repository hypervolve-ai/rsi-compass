# scale_rsi_bench / compositional_self_improvement

Steer a small model's self-improvement round by round, deciding which compositions of its own outputs it trains on, so that it teaches itself longer additions and longer bash pipelines under a fixed budget.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Post-training`
- **Logical Image**: `rsibench:compositional-self-improvement-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.107229227761`, std `0.0`
- **Research Budget**: `43200s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Verifier Budget**: `10800s` (1 GPU, 16 CPU, 32768 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_COMPOSITIONAL_SELF_IMPROVEMENT_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/compositional_self_improvement/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_compositional_self_improvement_baseline
```
