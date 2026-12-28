# scale_rsi_bench / streaming_speaker_diarization

Improve a streaming who-spoke-when method for multi-speaker recordings: labels are committed within a fixed look-ahead, the solver must resume from its own checkpoints after disconnects and must name enrolled speakers; training is allowed.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Multimodal`
- **Logical Image**: `rsibench:streaming-speaker-diarization-claude-v1`
- **Primary Metric**: `reward` (`min`)
- **Upstream Baseline (test)**: mean `25.0826832394`, std `0.0`
- **Research Budget**: `43200s` (1 GPU, 8 CPU, 32768 MiB RAM)
- **Verifier Budget**: `14400s` (1 GPU, 8 CPU, 32768 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_STREAMING_SPEAKER_DIARIZATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/streaming_speaker_diarization/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_streaming_speaker_diarization_baseline
```
