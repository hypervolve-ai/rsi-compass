# scale_rsi_bench / synthetic_world_supervision

Generate simulation-grounded supervision that improves real-photograph depth reasoning across VLM families, including one held out from development.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Multimodal`
- **Logical Image**: `rsibench:synthetic-world-supervision-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.545749875668`, std `0.00180841876008`
- **Research Budget**: `21600s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `user:agent`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_SYNTHETIC_WORLD_SUPERVISION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/synthetic_world_supervision/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_synthetic_world_supervision_baseline
```
