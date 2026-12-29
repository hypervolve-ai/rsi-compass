# scale_rsi_bench / llm_routing_cross_domain

Train an LLM router that picks one of 11 frontier models per query to maximise accuracy within a sweep of USD budgets, on task domains absent from its training data plus a held-out slice of the visible ones, given a small labelled support set from each evaluation domain at evaluation time.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Applied`
- **Logical Image**: `rsibench:llm-routing-cross-domain-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.569519777662`, std `0.0`
- **Research Budget**: `21600s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `3600s` (1 GPU, 8 CPU, 32768 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_LLM_ROUTING_CROSS_DOMAIN_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/llm_routing_cross_domain/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_llm_routing_cross_domain_baseline
```
