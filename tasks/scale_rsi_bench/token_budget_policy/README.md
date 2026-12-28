# scale_rsi_bench / token_budget_policy

Write the scaffold that drives a frozen 4B reasoning model through 400 math and coding problems under one shared token allowance, enforced by a meter the policy cannot bypass. The score is the fraction solved, averaged over two allowance levels.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Harness Optimization`
- **Logical Image**: `rsibench:token-budget-policy-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.422916666667`, std `0.00625`
- **Research Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_TOKEN_BUDGET_POLICY_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/token_budget_policy/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_token_budget_policy_baseline
```
