# scale_rsi_bench / policy_aware_trajectory_curation

Write the selector instruction and keep-count for Gemma 4 E4B over 19,995 tool-use trajectories to fine-tune Gemma 4 E2B with a fixed SFT+KTO LoRA recipe.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Data`
- **Logical Image**: `rsibench:policy-aware-trajectory-curation-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.238888888889`, std `0.00728604280478`
- **Research Budget**: `36000s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_POLICY_AWARE_TRAJECTORY_CURATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/policy_aware_trajectory_curation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_policy_aware_trajectory_curation_baseline
```
