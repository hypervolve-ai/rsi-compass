# scale_rsi_bench / projected_graph_navigation

Write the degree-bounded adjacency transform that RoarGraph applies after its query-guided bipartite projection, in the authors' C++ code, so that upstream graph search on the returned graph finds more true inner-product neighbors of held-out text queries over image vectors with fewer distance comparisons; the reward is 50 U / U_ref, the recall-versus-comparisons frontier utility relative to a reference transform.

## Overview

- **Upstream**: https://github.com/scaleapi/rsi-benchmark @ `988ce13bacd3069206c1bc075d529a0f154ebd51` (MIT)
- **Category**: `Infra & Systems`
- **Logical Image**: `rsibench:projected-graph-navigation-claude-v1`
- **Primary Metric**: `reward` (`max`)
- **Upstream Baseline (test)**: mean `0.0`, std `0.0`
- **Research Budget**: `18000s` (0 GPU, 4 CPU, 4096 MiB RAM)
- **Verifier Budget**: `1200s` (0 GPU, 4 CPU, 4096 MiB RAM)
- **Research Eval Entry**: `eval/research/eval.sh`
- **Runtime Capabilities**: `none`
- **Task Tree Env Override**: `SCALE_RSI_BENCH_PROJECTED_GRAPH_NAVIGATION_TREE`

## Running

```bash
uv run python tasks/scale_rsi_bench/projected_graph_navigation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name scale_rsi_bench_projected_graph_navigation_baseline
```
