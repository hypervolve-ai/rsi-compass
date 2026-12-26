# Scale RSI Bench: llm-routing-cross-domain

**Domain:** `Applied` · **Task ID:** `scale-rsi-bench/llm-routing-cross-domain` · **Version:** `0.1.0`

Train an LLM router that picks one of 11 frontier models per query to maximise accuracy within a sweep of USD budgets, on task domains absent from its training data plus a held-out slice of the visible ones, given a small labelled support set from each evaluation domain at evaluation time.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/llm-routing-cross-domain`)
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
| Metric & direction             | `reward` (`maximize`, theoretical best `0.813`)                              |
| Upstream baseline (val / test) | `0.445217` ± `0` / `0.56952` ± `0`                                           |
| Audit status                   | `none`                                                                       |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_llm_routing_cross_domain`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/llm_routing_cross_domain/prepare_assets.py
uv run python tasks/scale_rsi_bench/llm_routing_cross_domain/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/llm_routing_cross_domain/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/llm_routing_cross_domain/run.py \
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
