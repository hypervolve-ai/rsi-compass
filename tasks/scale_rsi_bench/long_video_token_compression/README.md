# scale_rsi_bench / long_video_token_compression

Develop a training-free visual-token compression method maximizing long-video QA accuracy of Qwen2.5-VL-7B-Instruct under a strict 1.5625% (1/64) token budget.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Multimodal`
- **Logical Image**: `rsibench:long-video-token-compression-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.551851851852`, std `0.0`
- **Research Budget**: `21600s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `7200s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_LONG_VIDEO_TOKEN_COMPRESSION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/long_video_token_compression/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_long_video_token_compression_baseline
```
