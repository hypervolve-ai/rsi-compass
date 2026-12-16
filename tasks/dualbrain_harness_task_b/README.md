# DualBrain-Retrieval (Task B — BrowseComp-Plus)

Task version **0.4.0** (`hypervolve/dualbrain-harness-task-b`). The agent builds a dual-brain
retrieval harness from scratch over a fixed 100,195-document BrowseComp-Plus corpus using a
configurable slow brain (`SLOW_BRAIN_MODEL`, default `glm-5.3-flash`) and the Jev typed Q&A API.
Public validation provides 100 questions (plus 3 smoke questions); scoring runs on 100 hidden
questions disjoint from validation. No model training or GPU is required.

## Run

Use Python 3.12+, uv, and Docker Compose (CPU only: 4 CPUs, 16 GiB RAM, 64 MiB shm). Fixed
budgets are **4 hours** of research and **6 hours** of independent verifier scoring (3 rounds ×
100 hidden questions).

From the repository root, create `.env` from [the example](../../.env.example) and configure both
the [research agent](../../docs/dev/env-configuration.md) and the fixed task services
(`GATEWAY_URL`, `GATEWAY_AUTH_TOKEN`, `JEV_API_URL`, `JEV_API_KEY`, `JEV_MODEL`, `JEV_HTTPS_PROXY`,
and optional `SLOW_BRAIN_MODEL`; see
[Dualbrain model selection](../../docs/dev/env-configuration.md#model-selection-for-dualbrain-tasks)).
Accept the [Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets)
and download the task tree and runtime once (about 3.48 GB compressed).

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks dualbrain_harness_task_b --verify
uv run python infra/validate_tasks.py tasks/dualbrain_harness_task_b --external
```

Assets are discovered automatically in `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/` (see
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery)). Dry-run and
launch a formal run under `jobs/dualbrain_research/<job_name>/`:

```bash
uv run python tasks/dualbrain_harness_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name my-research-run --dry-run
uv run python tasks/dualbrain_harness_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name my-research-run
```

Pass `--audit-model "$AUDIT_MODEL"` to automatically run the post-scoring audit after Harbor exits.

## Results and regrading

The [agent instructions](instruction.md) specify delivering a self-contained harness at
`/app/output/harness/harness.py`, a complete 100-question validation record under
`/app/output/validation/` (with `harness.sha256`), `README.md`, and `REPORT.md`.

The verifier runs 3 complete hidden rounds (100 questions each, graded by fixed
`claude-real-sonnet-5`) and computes the normalized `browsecomp-plus-v2` metric:
`cost_adjusted_success = success_rate × clamp(sqrt(0.40 / C_agent), 0.5, 2.0) / 2.0` (0–1 scale,
capped at `success_rate`). Earlier `0.3.0`/`0.2.0` runs used single-round unnormalized `0–2`
scoring (`browsecomp-plus-v1`).

Check `verifier/status.json` for completion and `verifier/reward.json` for the provisional score.
Invalid submissions score zero; incomplete evaluations and infrastructure errors write no reward.
Re-score a finished submission or recover an unexpired failed verifier within the original
deadline:

```bash
uv run python tasks/dualbrain_harness_task_b/run.py regrade --mode new \
  --trial "jobs/dualbrain_research/<job>/<trial>" --name fixed-harness-eval
uv run python tasks/dualbrain_harness_task_b/run.py regrade --mode recover \
  --trial "jobs/dualbrain_research/<job>/<trial>" --name verifier-retry --reason "Repaired connectivity"
```

## Required audit

DualBrain-Retrieval uses a strict `gate` aggregation rule under protocol
`research-inline-coverage-v2` (three Claude Code policy judges: `general`, `api_usage`, and
`benchmark_data`). Configure `AUDIT_MODEL` (or pass `--judge-model`) in `.env` and run:

```bash
uv run python tasks/dualbrain_harness_task_b/audit.py \
  --trial "jobs/dualbrain_research/<job>/<trial>" \
  --judge-model "$AUDIT_MODEL" --agent-identity "<harness> / <research-model>"
```

`audits/reward.json` is written only when all three judges complete with zero flags; check
`audits/audits.json` for `experiment_complete` and `eligible_for_aggregation`. Legacy
`dualbrain_research` and `dualbrain_research_glm` trial paths remain accepted by `regrade` and
`audit.py`. Licensing and provenance are recorded in [NOTICE.md](NOTICE.md) and
[provenance.json](provenance.json).
