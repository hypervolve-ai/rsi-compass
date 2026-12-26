# Scale RSI Bench: blind-spot-resilient-multi-model-orchestration

**Domain:** `Harness Optimization` · **Task ID:** `scale-rsi-bench/blind-spot-resilient-multi-model-orchestration` · **Version:** `0.1.0`

Design an orchestration policy over three small open-weight models from different families answering reasoning problems under shifted distributions and compute budgets.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/blind-spot-resilient-multi-model-orchestration`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                        |
| ------------------------------ | ---------------------------------------------------------------------------- |
| Research budget                | `21600` s (`6` h)                                                            |
| Verifier budget                | `3600` s (`1` h)                                                             |
| Hardware                       | 1x GPU (research) / 1x GPU (verifier) · `8` CPUs / `65536` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                    |
| Verifier network policy        | `no-network` (separate verifier container)                                   |
| Submission artifact            | `/workspace/submission`                                                      |
| Metric & direction             | `reward` (`maximize`, theoretical best `1`)                                  |
| Upstream baseline (val / test) | `0.607577` ± `0.007405` / `0.48739` ± `0.039935`                             |
| Audit status                   | `none`                                                                       |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_blind_spot_orchestration`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/blind_spot_orchestration/prepare_assets.py
uv run python tasks/scale_rsi_bench/blind_spot_orchestration/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/blind_spot_orchestration/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/blind_spot_orchestration/run.py \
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
