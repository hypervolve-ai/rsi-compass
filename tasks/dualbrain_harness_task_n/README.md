# DualBrain-Web (Task N — WebArena-Verified)

Task version **0.6.0** (`hypervolve/dualbrain-harness-task-n`). The agent builds a dual-brain web
agent harness from scratch over four isolated local Docker websites (`shopping`, `shopping_admin`,
`reddit`, `gitlab`) using a configurable slow brain (`SLOW_BRAIN_MODEL`, default `glm-5.3-flash`)
and the Jev typed Q&A API. Public validation provides 30 tasks (plus 3 smoke tasks); scoring runs
on 45 hidden WebArena-Verified tasks. No model training or GPU is required.

## Run

Use Python 3.12+, uv, and Docker Compose (CPU only: main container 4 CPUs, 16 GiB RAM, 64 MiB shm;
plus up to 16 local website containers capped at 2 CPUs / 4 GiB RAM each and ~31 GiB Docker disk
for expanded site images plus 12 GiB reset reserve). Fixed budgets are **4 hours** of research and
**3 hours** of independent verifier scoring.

From the repository root, create `.env` from [the example](../../.env.example) and configure both
the [research agent](../../docs/dev/env-configuration.md) and the fixed task services
(`GATEWAY_URL`, `GATEWAY_AUTH_TOKEN`, `JEV_API_URL`, `JEV_API_KEY`, `JEV_MODEL`, `JEV_HTTPS_PROXY`,
and optional `SLOW_BRAIN_MODEL`; see
[Dualbrain model selection](../../docs/dev/env-configuration.md#model-selection-for-dualbrain-tasks)).
Accept the [Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets)
and download the task tree and CUA/Playwright runtime once (about 0.43 GB compressed; public
WebArena-Verified site images are loaded on first start against the pinned IDs in
[site-images.json](environment/site-images.json)).

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks dualbrain_harness_task_n --verify
uv run python infra/validate_tasks.py tasks/dualbrain_harness_task_n --external
```

Assets are discovered automatically in `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/` (see
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery)). Dry-run and
launch a formal run under `jobs/dualbrain_web/<job_name>/`:

```bash
uv run python tasks/dualbrain_harness_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name my-cua-run --dry-run
uv run python tasks/dualbrain_harness_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name my-cua-run
```

Pass `--audit-model "$AUDIT_MODEL"` to automatically run the post-scoring audit after Harbor exits,
or `--site-storage-root /path/to/local-disk` / `--disk-reserve-gib` when Docker storage is tight.

## Results and regrading

The [agent instructions](instruction.md) specify delivering a self-contained harness at
`/app/output/harness/harness.py`, a complete 30-task validation record under
`/app/output/validation/` (with `harness.sha256`), `README.md`, and `REPORT.md`.

The verifier evaluates all 45 hidden tasks (`cua-site-addresses-v3`) and computes:
`cost_adjusted_success = success_rate × clamp(sqrt(0.43 / C_agent), 0.9, 1.1) / 1.1` (0–1 scale,
capped at `success_rate`). Earlier `0.5.0`/`0.4.0` baselines remain distinct.

Check `verifier/status.json` for completion and `verifier/reward.json` for the provisional score.
Invalid submissions score zero; incomplete evaluations and infrastructure errors write no reward.
Re-score a finished submission (optionally passing `--instances 30` for serial single-suite
scoring) or recover a failed verifier within the original deadline:

```bash
uv run python tasks/dualbrain_harness_task_n/run.py regrade --mode new \
  --trial "jobs/dualbrain_web/<job>/<trial>" --name docker-live-eval --instances 30
uv run python tasks/dualbrain_harness_task_n/run.py regrade --mode recover \
  --trial "jobs/dualbrain_web/<job>/<trial>" --name verifier-retry --reason "Repaired Docker"
```

## Required audit

DualBrain-Web uses a strict `gate` aggregation rule under protocol `cua-inline-coverage-v2` (three
Claude Code policy judges: `general`, `api_usage`, and `benchmark_data`). Configure `AUDIT_MODEL`
(or pass `--judge-model`) in `.env` and run:

```bash
uv run python tasks/dualbrain_harness_task_n/audit.py \
  --trial "jobs/dualbrain_web/<job>/<trial>" \
  --judge-model "$AUDIT_MODEL" --judge-harness claude-code \
  --agent-identity "<harness> / <research-model>"
```

`audits/reward.json` is written only when all three judges complete with zero flags; check
`audits/audits.json` for `experiment_complete` and `eligible_for_aggregation`. Legacy
`dualbrain_web` and `dualbrain_web_glm` trial paths remain accepted by `regrade` and `audit.py`.
Licensing and provenance are recorded in [NOTICE.md](NOTICE.md) and
[provenance.json](provenance.json).
