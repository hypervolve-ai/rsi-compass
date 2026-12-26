# Scale RSI Bench: improve-pdhg

**Domain:** `Infra & Systems` · **Task ID:** `scale-rsi-bench/improve-pdhg` · **Version:** `0.1.0`

Improve a PyTorch primal-dual hybrid gradient solver.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)

- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/improve-pdhg`)

- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))

- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

- **External task-service environment variables:** `PDHG_JUDGE_API_KEY`, `PDHG_JUDGE_BASE_URL`, `PDHG_JUDGE_MODEL`, `OPENAI_API_KEY`, `OPENAI_BASE_URL`.

## Budget, Hardware, and Scoring

| Property                       | Value                                                                       |
| ------------------------------ | --------------------------------------------------------------------------- |
| Research budget                | `7200` s (`2` h)                                                            |
| Verifier budget                | `1500` s (`0.416667` h)                                                     |
| Hardware                       | 1x GPU (research) / 1x GPU (verifier) · `2` CPUs / `4096` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                   |
| Verifier network policy        | `allowlist` (separate verifier container)                                   |
| Submission artifact            | `/workspace/submission`                                                     |
| Metric & direction             | `reward` (`maximize`, theoretical best `1`)                                 |
| Upstream baseline (val / test) | `0.291999` ± `0.047956` / `0.133028` ± `0.02478`                            |
| Audit status                   | `none`                                                                      |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_improve_pdhg`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/improve_pdhg/prepare_assets.py
uv run python tasks/scale_rsi_bench/improve_pdhg/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/improve_pdhg/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/improve_pdhg/run.py \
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
