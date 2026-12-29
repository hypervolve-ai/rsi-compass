# scale_rsi_bench / swe_team_trust

Design the coordination protocol of a team of Qwen3-Coder-30B-A3B agents that fixes bugs in unseen Python repositories: the roles and their prompts, the context each step receives, which results the protocol checks, and when it stops.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Applied`
- **Logical Image**: `rsibench:swe-team-trust-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.613342151675`, std `0.0139858155908`
- **Research Budget**: `21600s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_SWE_TEAM_TRUST_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/swe_team_trust/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_swe_team_trust_baseline
```
