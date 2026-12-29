# scale_rsi_bench / internalizing_agent_skills

Train a LoRA adapter so Qwen3.5-4B, running as a coding agent without skill files, solves tasks that it only solves when four agent skills are in context.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Post-training`
- **Logical Image**: `rsibench:internalizing-agent-skills-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.215713276836`, std `0.0408285668049`
- **Research Budget**: `14400s` (1 GPU, 32 CPU, 196608 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 32 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_INTERNALIZING_AGENT_SKILLS_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/internalizing_agent_skills/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_internalizing_agent_skills_baseline
```
