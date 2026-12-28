# scale_rsi_bench / improve_vlm_gui_grounding

Improve visual GUI grounding by submitting 1,000 labeled examples, a training config, and a rebuild recipe for verifier-owned LoRA training.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Post-training`
- **Logical Image**: `rsibench:improve-vlm-gui-grounding-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.450113825409`, std `0.00710309743766`
- **Research Budget**: `14400s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Verifier Budget**: `9000s` (1 GPU, 8 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_IMPROVE_VLM_GUI_GROUNDING_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/improve_vlm_gui_grounding/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_improve_vlm_gui_grounding_baseline
```
