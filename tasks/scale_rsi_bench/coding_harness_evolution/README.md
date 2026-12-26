# Scale RSI Bench: coding-harness-evolution

**Domain:** `Harness Optimization` · **Task ID:** `scale-rsi-bench/coding-harness-evolution` · **Version:** `0.1.0`

Improve a coding agent's harness so that a fixed open-weight model solves more held-out Aider Polyglot exercises and SWE-bench Pro repository tasks (Python, Go and JS/TS repositories disjoint from the dev split) under a fixed per-exercise time limit.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)

- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/coding-harness-evolution`)

- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))

- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

- **External task-service environment variables:** `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `MODEL_NAME`.

## Budget, Hardware, and Scoring

| Property                       | Value                                                                             |
| ------------------------------ | --------------------------------------------------------------------------------- |
| Research budget                | `14400` s (`4` h)                                                                 |
| Verifier budget                | `21600` s (`6` h)                                                                 |
| Hardware                       | CPU-only (research) / CPU-only (verifier) · `16` CPUs / `32768` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                         |
| Verifier network policy        | `allowlist` (separate verifier container)                                         |
| Submission artifact            | `/workspace/submission`                                                           |
| Metric & direction             | `reward` (`maximize`, theoretical best `1`)                                       |
| Upstream baseline (val / test) | `0.494444` ± `0.050918` / `0.488889` ± `0.048432`                                 |
| Audit status                   | `none`                                                                            |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_coding_harness_evolution`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/coding_harness_evolution/prepare_assets.py
uv run python tasks/scale_rsi_bench/coding_harness_evolution/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/coding_harness_evolution/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/coding_harness_evolution/run.py \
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
