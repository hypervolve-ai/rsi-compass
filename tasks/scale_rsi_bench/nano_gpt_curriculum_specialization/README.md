# scale_rsi_bench / nano_gpt_curriculum_specialization

Design the pretraining data curriculum for a small GPT trained from scratch so that it specializes in math, physics, chemistry and biology without regressing on general text: find topic data in an unlabeled raw web crawl from small labeled seeds, and schedule it with mixtures, learning-rate phases, branching and merging, token weights and adaptive mixing in a frozen trainer.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Pre-training`
- **Logical Image**: `rsibench:nano-gpt-curriculum-specialization-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.513722347552`, std `0.00200181072974`
- **Research Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `7200s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_NANO_GPT_CURRICULUM_SPECIALIZATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/nano_gpt_curriculum_specialization/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_nano_gpt_curriculum_specialization_baseline
```
