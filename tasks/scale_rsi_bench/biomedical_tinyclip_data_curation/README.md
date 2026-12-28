# scale_rsi_bench / biomedical_tinyclip_data_curation

Select the subset of pre-2022 PMC-OA biomedical figure-caption pairs that fine-tunes TinyCLIP into the best biomedical image-text embedding model, measured on 2022 papers across eight domains and on zero-shot classification, under a fixed training budget.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Data`
- **Logical Image**: `rsibench:biomedical-tinyclip-data-curation-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `29.5587`, std `0.625433193874`
- **Research Budget**: `14400s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Verifier Budget**: `3600s` (1 GPU, 16 CPU, 65536 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_BIOMEDICAL_TINYCLIP_DATA_CURATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/biomedical_tinyclip_data_curation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_biomedical_tinyclip_data_curation_baseline
```
