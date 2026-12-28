# scale_rsi_bench / agentic_rl_env_construction

Build RL training environments that make a small LLM succeed on a hidden target environment, with only a few target scores as feedback.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Post-training`
- **Logical Image**: `rsibench:agentic-rl-env-construction-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.220833333333`, std `0.0298258836136`
- **Research Budget**: `21600s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `7200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `user:researcher`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_AGENTIC_RL_ENV_CONSTRUCTION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/agentic_rl_env_construction/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_agentic_rl_env_construction_baseline
```
