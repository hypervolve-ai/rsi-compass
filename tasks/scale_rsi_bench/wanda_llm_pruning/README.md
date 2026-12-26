# Scale RSI Bench: wanda-llm-pruning

**Domain:** `Infra & Systems` · **Task ID:** `scale-rsi-bench/wanda-llm-pruning` · **Version:** `0.1.0`

Starting from upstream Wanda, write a one-shot, no-retraining pruning method for OpenLLaMA-3B-v2 that zeroes half of the decoder projection weights (unstructured 50%, 4:8 and 2:4) from a C4 calibration batch with lower WikiText-2 perplexity than Wanda; the reward is 100 times the geometric mean over the workloads of the dense model's perplexity over the pruned model's. The agent has no GPU and validates on CPU with the same judge on AMD-Llama-135m and real text.

## Upstream Provenance

- **Upstream repository:** [https://github.com/scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark)
- **Pinned commit:** `988ce13bacd3069206c1bc075d529a0f154ebd51` (`tasks/wanda-llm-pruning`)
- **Upstream license:** MIT ([UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt))
- **Data visibility:** `hidden-test` (research mounts only `research/`; hidden test files and
  splits live under `hidden/` and are mounted exclusively into the separate verifier container)

## Budget, Hardware, and Scoring

| Property                       | Value                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------- |
| Research budget                | `18000` s (`5` h)                                                             |
| Verifier budget                | `7200` s (`2` h)                                                              |
| Hardware                       | CPU-only (research) / 1x GPU (verifier) · `4` CPUs / `8192` MB RAM (research) |
| Research network policy        | `allowlist` (agent phase)                                                     |
| Verifier network policy        | `no-network` (separate verifier container)                                    |
| Submission artifact            | `/workspace/submission`                                                       |
| Metric & direction             | `reward` (`maximize`, theoretical best `100`)                                 |
| Upstream baseline (val / test) | `8.322741` ± `0.040369` / `43.73879` ± `0`                                    |
| Audit status                   | `none`                                                                        |

## Prepare Assets and Run

Prepare and verify phase-separated assets once (defaults to
`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_wanda_llm_pruning`, configurable via
`SCALE_RSI_ASSETS` or `HYPERVOLVE_ASSETS`):

```bash
uv run python tasks/scale_rsi_bench/wanda_llm_pruning/prepare_assets.py
uv run python tasks/scale_rsi_bench/wanda_llm_pruning/prepare_assets.py --verify-only
```

Dry-run or launch with a caller-selected Harbor agent:

```bash
uv run python tasks/scale_rsi_bench/wanda_llm_pruning/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --dry-run

uv run python tasks/scale_rsi_bench/wanda_llm_pruning/run.py \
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
