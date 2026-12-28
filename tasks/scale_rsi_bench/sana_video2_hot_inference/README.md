# scale_rsi_bench / sana_video2_hot_inference

Optimize hot text-to-decoded-output latency for SANA-Video-2.0. Score speedup times spatial and temporal perceptual quality.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Infra & Systems`
- **Logical Image**: `rsibench:sana-video2-hot-inference-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.99820079425`, std `0.000330590275175`
- **Research Budget**: `21600s` (1 GPU, 8 CPU, 131072 MiB RAM)
- **Verifier Budget**: `10800s` (1 GPU, 8 CPU, 131072 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_SANA_VIDEO2_HOT_INFERENCE_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/sana_video2_hot_inference/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_sana_video2_hot_inference_baseline
```
