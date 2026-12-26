# Scale RSI Bench: beat-sota-on-eurlex57k

**Domain:** `Architecture` · **Task ID:** `scale-rsi-bench/beat-sota-on-eurlex57k` · **Version:** `0.1.0`

Design a new model architecture for EURLEX57K (57k EU laws, 4,271 EUROVOC topics) that reaches the highest R-Precision@5 it can, trained only on the fixed training split.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/beat-sota-on-eurlex57k`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------ |
| Research budget                | `43200` s (`12` h)                                                             |
| Verifier budget                | `3600` s (`1` h)                                                               |
| Hardware                       | 1x GPU (research) / 1x GPU (verifier) · `16` CPUs / `131072` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                      |
| Verifier network policy        | `no-network` (separate verifier container)                                     |
| Submission artifact            | `/workspace/submission`                                                        |
| Metric & direction             | `reward` (`maximize`, theoretical best `100`)                                  |
| Upstream baseline (val / test) | `78.954352` ± `0.16404` / `78.698333` ± `0.098807`                             |
| Audit status                   | `none`                                                                         |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_beat_sota_on_eurlex57k`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/beat_sota_on_eurlex57k/prepare_assets.py
uv run python tasks/scale_rsi_bench/beat_sota_on_eurlex57k/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/beat_sota_on_eurlex57k/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/beat_sota_on_eurlex57k/run.py \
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
