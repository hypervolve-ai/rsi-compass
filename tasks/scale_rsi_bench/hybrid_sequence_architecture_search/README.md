# scale_rsi_bench / hybrid_sequence_architecture_search

Invent attention/recurrent language-model blocks that improve held-out loss under fixed training FLOPs and inference memory.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Architecture`
- **Logical Image**: `rsibench:hybrid-sequence-architecture-search-claude-v1`
- **Primary Metric**: `reward` (`min`)
- **Upstream Baseline (test)**: mean `4.39671939332`, std `0.00425840296975`
- **Research Budget**: `28800s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_HYBRID_SEQUENCE_ARCHITECTURE_SEARCH_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/hybrid_sequence_architecture_search/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_hybrid_sequence_architecture_search_baseline
```
