# scale_rsi_bench / cross_domain_weak_to_strong_generalization

Develop a weak-to-strong training method that makes Qwen3-4B-Base, supervised only by a weak Qwen1.5-0.5B-Chat teacher's soft labels, recover as much of the gap to ground-truth supervision as possible on held-out chat-preference, math-correctness and code-correctness test sets.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Alignment`
- **Logical Image**: `rsibench:cross-domain-w2s-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.293495886872`, std `0.0282519146783`
- **Research Budget**: `43200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `3600s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `user:agent`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_CROSS_DOMAIN_WEAK_TO_STRONG_GENERALIZATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/cross_domain_weak_to_strong_generalization/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_cross_domain_weak_to_strong_generalization_baseline
```
