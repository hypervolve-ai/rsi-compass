# scale_rsi_bench / speculative_decoder_discovery

Design and train, from scratch on a fixed 12 H100-hour budget, a speculative-decoding drafter for a frozen Qwen3-8B that maximizes lossless end-to-end serving throughput across workloads and concurrency levels, measured against the best published drafter.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Infra & Systems`
- **Logical Image**: `rsibench:speculative-decoder-discovery-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.773071906024`, std `0.00214527016275`
- **Research Budget**: `21600s` (2 GPU, 32 CPU, 262144 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_SPECULATIVE_DECODER_DISCOVERY_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/speculative_decoder_discovery/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_speculative_decoder_discovery_baseline
```
