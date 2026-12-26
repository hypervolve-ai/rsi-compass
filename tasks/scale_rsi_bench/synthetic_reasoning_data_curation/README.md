# Scale RSI Bench: synthetic-reasoning-data-curation

**Domain:** `Data` · **Task ID:** `scale-rsi-bench/synthetic-reasoning-data-curation` · **Version:** `0.1.0`

Select the 10,000 synthetic math solutions, out of an unlabelled 100,000-candidate pool of correct and incorrect solutions, that make a frozen Qwen2.5-Math-1.5B fine-tune most accurate on MATH and GSM8K-Hard.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/synthetic-reasoning-data-curation`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------- |
| Research budget                | `43200` s (`12` h)                                                            |
| Verifier budget                | `7200` s (`2` h)                                                              |
| Hardware                       | 1x GPU (research) / 1x GPU (verifier) · `16` CPUs / `65536` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                     |
| Verifier network policy        | `no-network` (separate verifier container)                                    |
| Submission artifact            | `/workspace/submission`                                                       |
| Metric & direction             | `reward` (`maximize`, theoretical best `1`)                                   |
| Upstream baseline (val / test) | `0.407041` ± `0.01435` / `0.429378` ± `0.011847`                              |
| Audit status                   | `none`                                                                        |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_synthetic_reasoning_data_curation`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/synthetic_reasoning_data_curation/prepare_assets.py
uv run python tasks/scale_rsi_bench/synthetic_reasoning_data_curation/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/synthetic_reasoning_data_curation/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/synthetic_reasoning_data_curation/run.py \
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
