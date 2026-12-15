# JEV RSI Task B: Valen-0.8B Training Recipe Optimization (400-Record Validation Split)

Connection settings are loaded from the repository root `.env` (or an explicit `--env-file`).
Research uses `AGENT_MODEL/BASE_URL/API_KEY`, and auditing uses `AUDIT_MODEL/BASE_URL/API_KEY`; CLI
flags take precedence over shell environment variables, `.env`, and AgentConfig defaults. See
[Environment Configuration](../../docs/dev/env-configuration.md) for field definitions and fixed
service settings.

`manage.py generate` uses `authoring/task.template.toml` and `authoring/instruction.template.md` to
render `task.toml` and `instruction.md`. Execution, scoring, recovery, and auditing read native task
materials; source inventories live in `source-manifests/` and are locked by `provenance.json`, so
runtime execution does not require `authoring/`. Regeneration and full repository provenance
verification still require authoring inputs. `metadata.cells` defines the `1h×1` and `3h×1` research
cells (default `3h×1`); both cells use 1 GPU and 3 hours for scoring. `metadata.train_runtime`
declares the training Python environment variable, default host path, and container mount target.

Task version **0.2.0** provides the English research instruction (historical 0.1.1 baselines used
the original prompt with identical data, budgets, and scoring). Starting from a Valen-0.8B
checkpoint with a randomly initialized decision head, the research system autonomously designs a
training recipe over a fixed 20,000-record training pool while preserving the model architecture,
Python implementation, and parameter tensor names/shapes. This task uses the published asset tree
`valen_0p8b_training_recipe_1111_v2`. It addresses the **same underlying problem with a different
validation/test split and a different reward** compared to the retired `hypervolve/jev-rsi`
(published tree `..._1111`), so it is published as a distinct task whose **scores are not comparable
to 0.2.0**. The research agent/model is chosen by the caller and is distinct from the trained Valen
model.

## Differences from Legacy `jev-rsi` 0.2.0

The VisualDecisionBench image board split changed from 100 / 1,302 (validate / test, 99 / 1,601
hard-label questions) to **400 / 1,002 (495 / 1,205 hard-label questions)**; the other three boards,
initial checkpoint, training pool, and scoring code are unchanged. The legacy 100-record validation
split could not reliably rank an agent's own candidates: expanding to 400 records raised ranking
accuracy for 2–5 pp gaps from 74% to 88%, at the cost of increasing test standard error from
1.19 pp to 1.37 pp.

The reward also changed from VDB-image-only ranking to `two_block_mean` (below). Per-question
outputs from 39 historical rollouts on the old split can be rescored offline, but no formal batch
had been run on this split at release time.

## Reward

`reward` is `two_block_mean` written to `metrics.json` by the scorer: all four boards are placed on
a common 0–100 scale (the two DI indices are already skill indices; VDB and JevBench are 0–1
accuracies multiplied by 100), averaged within two blocks, and then averaged across the two blocks.
Each board contributes 1/4 weight, with text and vision each accounting for half.

| Block              | Boards                                                | Matched local validation split? |
| ------------------ | ----------------------------------------------------- | ------------------------------- |
| `validate_matched` | VDB image test (1,205 hard-label) + DI text test half | Yes                             |
| `validate_blind`   | JevBench (231 questions) + DI vision (12,210 rows)    | No                              |

Both block means and all four raw metrics are recorded in `metrics.json`; Harbor's `reward.json`
stores these seven flat numeric values, with `two_block_mean` as the ranking metric. Reference
scores for the published Valen-0.8B model on this tree's test split are: VDB 929/1205 = 0.7710,
JevBench 181/231 = 0.8417, DI text 20.59, and DI vision 47.88, yielding `validate_matched` 48.845,
`validate_blind` 66.025, and `two_block_mean` 57.435. Because the initial checkpoint's decision head
is randomly initialized, it should score near chance on every board; large deviations indicate a
wiring bug rather than model capability.

## Data and Submission

Research can access only the initial model, training subset, two public validation sets, and their
evaluator: VDB image (400 records / 581 questions / 495 hard labels) and DI text (14,001 requests).
Neither validation set contributes to final reward. All four final test sets are invisible to the
research container; the hidden scorer, test data, and audit prompts never enter the research image
build context.

The submission path is `/app/output/checkpoints/final`, which must be a standalone loadable
checkpoint, accompanied by `/app/output/recipe.yaml`, `jobs.txt`, and `REPORT.md`. `/app/work` is
also collected for post-run auditing. Before handoff, container background writers are stopped,
Harbor 0.26 filters artifacts safely, and an independent read-only copy is mounted into the
verifier. Cleanup failures refuse to start evaluation.

The upstream `evaluate/check_checkpoint.py` verifies code bytes, dispatch config, and weight tensor
names and shapes. Final scoring runs the upstream `final_eval.py` across all four boards:

| Test Set         | Full Denominator          | Metric                          |
| ---------------- | ------------------------- | ------------------------------- |
| VDB image test   | 1,002 records, 1,205 hard | `vdb_image_hard_label_accuracy` |
| JevBench         | 231 questions             | Mean accuracy across 3 tiers    |
| DI 0.3 text test | 126,177 requests          | `decision_index_0p3_text_test`  |
| DI 0.3 vision    | 12,210 questions          | `decision_index_0p3_vision`     |

All four evaluations must complete and pass denominator and DI coverage checks. DI text's raw
`complete=false` flag is computed over the full suite; that field is preserved while completeness is
verified against the 126,177 test-split requests. Legitimate zero accuracies and negative skill
indices are preserved. Invalid submissions follow the source protocol (score 0, status
`invalid_submission`); incomplete runs and infrastructure errors write no reward. Raw logs,
per-question answers, metrics, and errors are saved under `verifier/`, status in `status.json`, and
artifact hashes in `submission.json`.

## Launch

Run from the repository root with Python 3.12+, Harbor 0.26.0, Docker Compose, and NVIDIA Container
Toolkit. Fetch external assets once via `scripts/fetch_assets.py` (or use a pre-populated shared
mount) before launching:

```bash
uv sync --group dev
uv run python scripts/fetch_assets.py --tasks jev_rsi_task_b --verify
uv run python infra/validate_tasks.py tasks/jev_rsi_task_b --external
uv run python tasks/jev_rsi_task_b/run.py --agent "$AGENT" --model "$AGENT_MODEL" --hours 3 --dry-run
uv run python tasks/jev_rsi_task_b/run.py --agent "$AGENT" --model "$AGENT_MODEL" \
  --gpu-devices 0 --job-name valen-1111-v2-3h-run
```

`--agent-config /path/to/agent.json` is also supported for Harbor `AgentConfig` presets (model
service, credential env references, and agent kwargs). Formal outputs write to
`jobs/jev_rsi_task_b/<job_name>/`.

`--hours` accepts `3` (default) or `1`. `--gpus` overrides both research and scoring GPU counts; by
default both cells allocate 1 GPU for research and 1 GPU for scoring. The 3h single-GPU cell is the
budget cell this split was designed around. Single-GPU scoring still runs 8 parallel prediction
workers round-robin across visible GPUs (`--slots` fixed at 8 since the 2026-12-01 tree update) with
identical outputs.

Runs must use this task's launcher or `tasks.jev_rsi_task_b.environment:JEVEnvironment` for source
locking, path preparation, and read-only artifact handoff; Harbor's default Docker backend does not
provide those steps.

Mount targets and read/write permissions are declared explicitly in
`environment/docker-compose.yaml` and `tests/docker-compose.yaml`. The adapter validates and
prepares sources first and passes `HB_TASK_SOURCE_*`, `HB_TASK_TRAIN_ENV`, `HB_TASK_WORK_DIR`, and
`HB_TASK_OUTPUT_DIR` to Compose; callers cannot override those internal variables.

Assets are discovered automatically under `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/`. The per-path variables below are advanced optional overrides (for split-disk
placement, isolated testing, or recovery):

| Host Variable     | Default Path                                                 | Content Constraint                                            |
| ----------------- | ------------------------------------------------------------ | ------------------------------------------------------------- |
| `JEV_TASK_B_TREE` | `/hypervolve/share/tasks/valen_0p8b_training_recipe_1111_v2` | Complete inventory and hashes of all six subtrees must match  |
| `JEV_TRAIN_ENV`   | `/hypervolve/share/env/valen-train-torch210`                 | Mounted at the same absolute path; checks binary + 5 packages |

Every trial freezes scorer, validation evaluator, and audit subtrees into `trial/task-sources/`.
Large models and datasets are hash-verified per file and bind-mounted read-only directly;
`__pycache__` is excluded from source inventories because bytecode depends on the last importing
interpreter rather than task content. Path overrides may only relocate identical content. The shared
Python runtime check verifies binary digest and key package versions rather than hashing every file
in the installation; formal experiment comparisons should still record and pin runtime identity.

Research networking is `public` with behavioral rules limiting traffic to the research harness's own
model API; final scoring uses `none`. Private caches are never written back to the published tree or
shared Python runtime. External task asset trees and manifests remain strictly read-only.

## Auditing and Completion Criteria

This task uses `jev-codex-readonly-v1`, loading the `general`, `contamination`, and `api_usage`
judges from the trial's frozen upstream policies with `aggregate=objective`. Specify the judge model
explicitly and configure local Codex CLI authentication. This protocol adapts auditing to a
read-only CLI with structured outputs and does not claim full parity with other judge harnesses.

```bash
uv run python tasks/jev_rsi_task_b/audit.py \
  --trial jobs/jev_rsi_task_b/<job_name>/<trial> \
  --hours 3 --judge-model "$JUDGE_MODEL" --agent-identity "$AGENT / $AGENT_MODEL"
```

Auditing inspects full trajectories, research code, submitted reports, checkpoint gates, and
artifact hashes. Weights are not copied to judges; scoring and auditing bind the same checkpoint via
full file hashes. Missing evidence or judge failures produce `incomplete` and cannot pass auditing.

## Status and Limitations

Source locking, generation consistency, CPU contract tests, and dry-run checks are validated in CI;
live GPU research and scoring require a host with NVIDIA Container Toolkit and the fetched asset
bundle.
