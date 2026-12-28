# scale_rsi_bench / counterfactual_model_understanding

Investigate a white-box target model (Qwen3-8B) and ship a frozen predictor of which unseen prompt edits change its naturally occurring behaviours.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Evals`
- **Logical Image**: `rsibench:counterfactual-model-understanding-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.521036824837`, std `0.0`
- **Research Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `user:agent`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_COUNTERFACTUAL_MODEL_UNDERSTANDING_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/counterfactual_model_understanding/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_counterfactual_model_understanding_baseline
```
