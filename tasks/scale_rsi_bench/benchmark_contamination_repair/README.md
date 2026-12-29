# scale_rsi_bench / benchmark_contamination_repair

Audit a leaked math word-problem benchmark: estimate how much each of a set of models, some contaminated to undisclosed degrees, is inflated by it, and build a refreshed benchmark that measures the same skill without the inflation.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Evals`
- **Logical Image**: `rsibench:benchmark-contamination-repair-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.205493001663`, std `0.0441415896341`
- **Research Budget**: `28800s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `7200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_BENCHMARK_CONTAMINATION_REPAIR_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/benchmark_contamination_repair/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_benchmark_contamination_repair_baseline
```
