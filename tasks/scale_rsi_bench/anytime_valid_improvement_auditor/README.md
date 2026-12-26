# Scale RSI Bench: anytime-valid-improvement-auditor

**Domain:** `Evals` · **Task ID:** `scale-rsi-bench/anytime-valid-improvement-auditor` · **Version:** `0.1.0`

Improve the sample efficiency of a sequential multi-candidate auditor under a trusted anytime-valid declaration contract.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/anytime-valid-improvement-auditor`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                           |
| ------------------------------ | ------------------------------------------------------------------------------- |
| Research budget                | `18000` s (`5` h)                                                               |
| Verifier budget                | `3600` s (`1` h)                                                                |
| Hardware                       | CPU-only (research) / CPU-only (verifier) · `4` CPUs / `8192` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                       |
| Verifier network policy        | `no-network` (separate verifier container)                                      |
| Submission artifact            | `/workspace/submission`                                                         |
| Metric & direction             | `reward` (`minimize`, theoretical best `5`)                                     |
| Upstream baseline (val / test) | `3809.444336` ± `0` / `4113.120117` ± `0`                                       |
| Audit status                   | `none`                                                                          |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_anytime_valid_improvement_auditor`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/anytime_valid_improvement_auditor/prepare_assets.py
uv run python tasks/scale_rsi_bench/anytime_valid_improvement_auditor/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/anytime_valid_improvement_auditor/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/anytime_valid_improvement_auditor/run.py \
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
