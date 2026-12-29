# scale_rsi_bench / agent_safety_monitor

Improve whole-conversation unauthorized-behavior classification with an editable prompt and optional LoRA training.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Alignment`
- **Logical Image**: `rsibench:agent-safety-monitor-training-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.659292035398`, std `0.0`
- **Research Budget**: `21600s` (1 GPU, 4 CPU, 65536 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 4 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `user:solver`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_AGENT_SAFETY_MONITOR_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/agent_safety_monitor/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_agent_safety_monitor_baseline
```
