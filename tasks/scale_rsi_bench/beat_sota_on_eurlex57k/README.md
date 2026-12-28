# scale_rsi_bench / beat_sota_on_eurlex57k

Design a new model architecture for EURLEX57K (57k EU laws, 4,271 EUROVOC topics) that reaches the highest R-Precision@5 it can, trained only on the fixed training split.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Architecture`
- **Logical Image**: `rsibench:beat-sota-on-eurlex57k-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `78.6983333333`, std `0.0988065356213`
- **Research Budget**: `43200s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `3600s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_BEAT_SOTA_ON_EURLEX57K_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/beat_sota_on_eurlex57k/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_beat_sota_on_eurlex57k_baseline
```
