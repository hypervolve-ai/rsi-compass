# scale_rsi_bench / legal_retrieval_augmented_reasoning

Improve retrieval and long-form Korean legal reasoning over a fixed corpus.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Applied`
- **Logical Image**: `rsibench:legal-retrieval-augmented-reasoning-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `25.7289080756`, std `0.142925571033`
- **Research Budget**: `43200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_LEGAL_RETRIEVAL_AUGMENTED_REASONING_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/legal_retrieval_augmented_reasoning/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_legal_retrieval_augmented_reasoning_baseline
```
