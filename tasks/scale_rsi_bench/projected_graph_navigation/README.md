# Scale RSI Bench: projected-graph-navigation

**Domain:** `Infra & Systems` · **Task ID:** `scale-rsi-bench/projected-graph-navigation` · **Version:** `0.1.0`

Write the degree-bounded adjacency transform that RoarGraph applies after its query-guided bipartite projection, in the authors' C++ code, so that upstream graph search on the returned graph finds more true inner-product neighbors of held-out text queries over image vectors with fewer distance comparisons; the reward is 50 U / U_ref, the recall-versus-comparisons frontier utility relative to a reference transform.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/projected-graph-navigation`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                           |
| ------------------------------ | ------------------------------------------------------------------------------- |
| Research budget                | `18000` s (`5` h)                                                               |
| Verifier budget                | `1200` s (`0.333333` h)                                                         |
| Hardware                       | CPU-only (research) / CPU-only (verifier) · `4` CPUs / `4096` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                       |
| Verifier network policy        | `no-network` (separate verifier container)                                      |
| Submission artifact            | `/workspace/submission`                                                         |
| Metric & direction             | `reward` (`maximize`, theoretical best `100`)                                   |
| Upstream baseline (val / test) | `23.966914` ± `0` / `0` ± `0`                                                   |
| Audit status                   | `none`                                                                          |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_projected_graph_navigation`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/projected_graph_navigation/prepare_assets.py
uv run python tasks/scale_rsi_bench/projected_graph_navigation/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/projected_graph_navigation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/projected_graph_navigation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name baseline
```

To execute on a remote cluster backend without local Docker or local GPUs, pass
`--env-backend infra.cluster_environment:ClusterSandboxEnvironment` and your operator-local
cluster profile (`RSI_CLUSTER_CONFIG` or `--env-kwarg cluster_config=/path/to/cluster.yaml`).
See [Scale RSI Bench Integration](../../../docs/dev/scale-rsi-bench.md) for architecture details and
runtime image mapping notes.

## Reference Baseline

[solution/solve.sh](solution/solve.sh) runs the upstream packaged baseline script
(`/workspace/baseline/baseline.sh`) to generate the canonical baseline submission under
`/workspace/submission`.
