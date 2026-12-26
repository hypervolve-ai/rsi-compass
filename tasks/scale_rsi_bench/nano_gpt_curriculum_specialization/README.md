# Scale RSI Bench: nano-gpt-curriculum-specialization

**Domain:** `Pre-training` · **Task ID:** `scale-rsi-bench/nano-gpt-curriculum-specialization` · **Version:** `0.1.0`

Design the pretraining data curriculum for a small GPT trained from scratch so that it specializes in math, physics, chemistry and biology without regressing on general text: find topic data in an unlabeled raw web crawl from small labeled seeds, and schedule it with mixtures, learning-rate phases, branching and merging, token weights and adaptive mixing in a frozen trainer.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/nano-gpt-curriculum-specialization`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                          |
| ------------------------------ | ------------------------------------------------------------------------------ |
| Research budget                | `14400` s (`4` h)                                                              |
| Verifier budget                | `7200` s (`2` h)                                                               |
| Hardware                       | 1x GPU (research) / 1x GPU (verifier) · `16` CPUs / `131072` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                      |
| Verifier network policy        | `no-network` (separate verifier container)                                     |
| Submission artifact            | `/workspace/submission`                                                        |
| Metric & direction             | `reward` (`maximize`, theoretical best `3.685`)                                |
| Upstream baseline (val / test) | `0.497498` ± `0.004741` / `0.513722` ± `0.002002`                              |
| Audit status                   | `none`                                                                         |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_nano_gpt_curriculum_specialization`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/nano_gpt_curriculum_specialization/prepare_assets.py
uv run python tasks/scale_rsi_bench/nano_gpt_curriculum_specialization/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/nano_gpt_curriculum_specialization/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/nano_gpt_curriculum_specialization/run.py \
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
