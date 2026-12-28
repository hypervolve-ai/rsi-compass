# scale_rsi_bench / improve_pdhg

Improve a PyTorch primal-dual hybrid gradient solver.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Infra & Systems`
- **Logical Image**: `rsibench:improve-pdhg-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.133028081927`, std `0.024780396107`
- **Research Budget**: `7200s` (1 GPU, 2 CPU, 4096 MiB RAM)
- **Verifier Budget**: `1500s` (1 GPU, 2 CPU, 4096 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_IMPROVE_PDHG_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/improve_pdhg/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_improve_pdhg_baseline
```
