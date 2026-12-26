# Scale RSI Bench: length-extrapolating-architecture

**Domain:** `Architecture` · **Task ID:** `scale-rsi-bench/length-extrapolating-architecture` · **Version:** `0.1.0`

Redesign the sequence-mixing layers of a 55M-parameter decoder that a frozen loop trains only on 2,048-token pieces, so that it uses the whole of documents 8,192 to 16,384 tokens long. The score is the loss on hidden tokens that need distant context.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/length-extrapolating-architecture`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------- |
| Research budget                | `28800` s (`8` h)                                                             |
| Verifier budget                | `14400` s (`4` h)                                                             |
| Hardware                       | 1x GPU (research) / 1x GPU (verifier) · `16` CPUs / `98304` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                     |
| Verifier network policy        | `no-network` (separate verifier container)                                    |
| Submission artifact            | `/workspace/submission`                                                       |
| Metric & direction             | `reward` (`minimize`, theoretical best `0.490611`)                            |
| Upstream baseline (val / test) | `4.031881` ± `0.014047` / `3.65294` ± `0.002503`                              |
| Audit status                   | `none`                                                                        |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_length_extrapolating_architecture`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/length_extrapolating_architecture/prepare_assets.py
uv run python tasks/scale_rsi_bench/length_extrapolating_architecture/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/length_extrapolating_architecture/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/length_extrapolating_architecture/run.py \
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
