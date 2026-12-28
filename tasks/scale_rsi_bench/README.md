# Scale RSI Bench Suite

This directory contains **38 verified Harbor 0.26 task packages** generated from the
**Task Tree v1.4** release of MIT-licensed
[Scale RSI Bench](https://github.com/scaleapi/rsi-benchmark)
(`988ce13bacd3069206c1bc075d529a0f154ebd51`) across all 10 upstream domains.

## Layout

- `tasks/scale_rsi_bench/<slug>/`: standalone Harbor 0.26 task package generated from Task Tree v1.4:
  - `task.toml`: Harbor manifest with pinned budgets, resources, network modes, and `logical_image`.
  - `instruction.md`: verbatim upstream task prompt.
  - `UPSTREAM_LICENSE.txt`: upstream MIT license text.
  - `solution/solve.sh`: upstream baseline solution script.
  - `environment/`: portable wrapper `Dockerfile` referencing the task's logical image
    (`rsibench:<upstream_slug>-claude-v1`, or `v2` for `adaptive_latent_reasoning`), phase-aware
    `entrypoint.sh`, `finish_research.py`, declarative `bootstrap.sh`, `bootstrap_runtime.py`,
    `bootstrap_research.json`, and research-phase `docker-compose.yaml`.
  - `tests/`: verifier-phase `docker-compose.yaml` (mounting the wrapper at `/opt/task-tests` so
    `bootstrap_runtime.py test` can populate `/tests` cleanly), `test.sh`, and `grade.py`.
  - `environment.py`: `GeneratedTaskMixin` and `GeneratedTaskEnvironment` implementing phase
    mount isolation, GPU checks, external-service non-secret freezing, and `allowlist` egress.
  - `run.py`: standard RSI-Compass Harbor launcher (`jobs/scale_rsi_bench_<slug>/`).
  - `source-manifests/*.json.gz`: SHA-256 inventories sliced from Task Tree
    `asset_inventory.json.gz` (plus `eval_research` / `eval_test` wrappers), separating
    `models_research` and `models_test` for split-model tasks.
  - `provenance.json`: upstream commit/digest metadata, `external_sources` declarations
    (defaulting to `/hypervolve/share/tasks/scale_rsi_bench/<slug>`, overridable via
    `SCALE_RSI_BENCH_<SLUG>_TREE`), and per-file wrapper SHA-256 digests.

All heavy assets (`assets/research/`, `assets/test/`, `assets/models/`) and `eval/{research,test}/`
live exclusively in the read-only published Task Tree and are never committed to this repository.

## Quick Start

```bash
# Validate all 38 task definitions and provenance checksums
uv run python infra/validate_tasks.py tasks/scale_rsi_bench/*/task.toml

# Verify external Task Tree assets on a smaller task (avoid hashing all ~1.1 TB at once)
uv run python infra/validate_tasks.py --external tasks/scale_rsi_bench/online_feature_scheduling/task.toml

# Dry-run with a caller-selected Harbor agent
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name ofs_dry_run \
  --dry-run
```

For architecture decisions, domain coverage, and operational notes, see:

- [Scale RSI Bench Integration Design](../../docs/design/scale-rsi-bench-integration.md)
- [Scale RSI Bench Development and Operations Guide](../../docs/dev/scale-rsi-bench.md)
