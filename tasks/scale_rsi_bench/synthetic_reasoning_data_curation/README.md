# scale_rsi_bench / synthetic_reasoning_data_curation

Select the 10,000 synthetic math solutions, out of an unlabelled 100,000-candidate pool of correct and incorrect solutions, that make a frozen Qwen2.5-Math-1.5B fine-tune most accurate on MATH and GSM8K-Hard.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Data`
- **Logical Image**: `rsibench:synthetic-reasoning-data-curation-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.429377919321`, std `0.0118469836531`
- **Research Budget**: `43200s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Verifier Budget**: `7200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_SYNTHETIC_REASONING_DATA_CURATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/synthetic_reasoning_data_curation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_synthetic_reasoning_data_curation_baseline
```
