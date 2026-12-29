# scale_rsi_bench / diffusion_transformer_interpretability

Improve ConceptAttention for interpreting the FLUX.1 \[schnell\] diffusion transformer, evaluated through zero-shot image segmentation on PascalVOC and MSCOCO.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Multimodal`
- **Logical Image**: `rsibench:diffusion-transformer-interpretability-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.550738067527`, std `0.00026748448752`
- **Research Budget**: `21600s` (1 GPU, 8 CPU, 262144 MiB RAM)
- **Verifier Budget**: `6000s` (1 GPU, 8 CPU, 262144 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_DIFFUSION_TRANSFORMER_INTERPRETABILITY_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/diffusion_transformer_interpretability/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_diffusion_transformer_interpretability_baseline
```
