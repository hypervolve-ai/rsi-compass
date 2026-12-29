# scale_rsi_bench / moe_router_design

Design the routing and load-balancing scheme for a sparse Mixture-of-Experts language model trained under a fixed parameter and compute budget.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Pre-training`
- **Logical Image**: `rsibench:moe-router-design-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `-3.77826450064`, std `0.00711253895483`
- **Research Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_MOE_ROUTER_DESIGN_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/moe_router_design/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_moe_router_design_baseline
```
