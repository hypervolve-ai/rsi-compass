# scale_rsi_bench / llm_hpo_harness

Improve a minimal LLM-driven hyperparameter optimization harness for LM pretraining (classical HPO, LLMs, or both), so it finds better configs under a fixed budget of about 40 five-minute trials.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Harness Optimization`
- **Logical Image**: `rsibench:llm-hpo-harness-claude-v1`
- **Primary Metric**: `reward` (`min`)
- **Upstream Baseline (test)**: mean `0.551384666667`, std `0.01259168878`
- **Research Budget**: `43200s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_LLM_HPO_HARNESS_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/llm_hpo_harness/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_llm_hpo_harness_baseline
```
