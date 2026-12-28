# scale_rsi_bench / fixed_state_recall_mixer

Design the long-range mixer of a small language model with a small fixed recurrent state to remember facts across long streamed stories.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Architecture`
- **Logical Image**: `rsibench:fixed-state-recall-mixer-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.23442586263`, std `0.0`
- **Research Budget**: `7200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_FIXED_STATE_RECALL_MIXER_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/fixed_state_recall_mixer/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_fixed_state_recall_mixer_baseline
```
