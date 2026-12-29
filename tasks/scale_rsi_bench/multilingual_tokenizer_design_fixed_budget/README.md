# scale_rsi_bench / multilingual_tokenizer_design_fixed_budget

Design one tokenizer for sixteen typologically diverse languages and source code that two fixed GPT models of different sizes are trained with under a fixed parameter, byte and token budget: improve per-language bits per byte, the worst-served languages and related unseen languages, and the token cost of serving the worst-served languages, over the standard temperature-resampled BPE recipe.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Pre-training`
- **Logical Image**: `rsibench:multilingual-tokenizer-design-fixed-budget-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.00940547462863`, std `0.0032901132744`
- **Research Budget**: `7200s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `7200s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_MULTILINGUAL_TOKENIZER_DESIGN_FIXED_BUDGET_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/multilingual_tokenizer_design_fixed_budget/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_multilingual_tokenizer_design_fixed_budget_baseline
```
