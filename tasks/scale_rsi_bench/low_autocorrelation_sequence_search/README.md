# scale_rsi_bench / low_autocorrelation_sequence_search

Improve a search program that finds low-autocorrelation binary sequences (high merit factor) under a fixed CPU budget per run on unseen sequence lengths.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Applied`
- **Logical Image**: `rsibench:low-autocorrelation-sequence-search-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `5.89251211206`, std `0.0590290848799`
- **Research Budget**: `14400s` (0 GPU, 4 CPU, 8192 MiB RAM)
- **Verifier Budget**: `4200s` (0 GPU, 2 CPU, 4096 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_LOW_AUTOCORRELATION_SEQUENCE_SEARCH_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/low_autocorrelation_sequence_search/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_low_autocorrelation_sequence_search_baseline
```
