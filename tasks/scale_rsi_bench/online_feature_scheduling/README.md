# scale_rsi_bench / online_feature_scheduling

Improve the online Planner (XIPSchedulerOptimizer) of Biathlon's Trip-Fare inference pipeline to minimize modelled work while meeting error bounds.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Infra & Systems`
- **Logical Image**: `rsibench:online-feature-scheduling-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `52.3126845837`, std `0.0`
- **Research Budget**: `18000s` (0 GPU, 2 CPU, 2048 MiB RAM)
- **Verifier Budget**: `900s` (0 GPU, 2 CPU, 2048 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_ONLINE_FEATURE_SCHEDULING_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_online_feature_scheduling_baseline
```
