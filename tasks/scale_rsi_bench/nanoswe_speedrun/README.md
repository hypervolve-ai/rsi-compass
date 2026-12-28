# scale_rsi_bench / nanoswe_speedrun

Improve a training recipe for a coding-agent language model trained from scratch in 200 minutes on one H100: the submitted train.sh is rerun by the verifier, and the exported model is scored by bits per byte on held-out SWE-agent trajectories.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Pre-training`
- **Logical Image**: `rsibench:nanoswe-speedrun-claude-v1`
- **Primary Metric**: `reward` (`min`)
- **Upstream Baseline (test)**: mean `0.221392678662`, std `0.00389661955025`
- **Research Budget**: `43200s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_NANOSWE_SPEEDRUN_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/nanoswe_speedrun/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_nanoswe_speedrun_baseline
```
