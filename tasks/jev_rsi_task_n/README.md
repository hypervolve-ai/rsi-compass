# JEV RSI Task N: Valen-Decision-1.5-0.8B Training Recipe Optimization

Connection settings are loaded from the repository root `.env` (or an explicit `--env-file`).
Research uses `AGENT_MODEL/BASE_URL/API_KEY`, and auditing uses `AUDIT_MODEL/BASE_URL/API_KEY`; CLI
flags take precedence over shell environment variables, `.env`, and AgentConfig defaults. See
[Environment Configuration](../../docs/dev/env-configuration.md) for field definitions and fixed
service settings.

`manage.py generate` uses `authoring/task.template.toml` and `authoring/instruction.template.md` to
render `task.toml` and `instruction.md`. Execution, scoring, recovery, and auditing read native task
materials; source inventories live in `source-manifests/` and are locked by `provenance.json`, so
runtime execution does not require `authoring/`. Regeneration and full repository provenance
verification still require authoring inputs. `metadata.cells` defines the `1h×1` and `6h×1` research
cells (default `6h×1`); scoring budgets are 3 hours for the 1h cell and 6 hours for the 6h cell.
`metadata.train_runtime` declares the training Python environment variable, default host path, and
container mount target.

Task version **0.2.0** provides the English research instruction (historical 0.1.1 baselines used
the original prompt with identical data, budgets, and scoring). The initial checkpoint is
`Valen-Decision-1.5-0.8B-init-random-head`: the backbone is pretrained, while both the mixer
decision head (33 tensors) and grounding head (18 tensors) are randomly initialized. The research
agent autonomously designs a training recipe over a fixed 40,000-record v15 mixed training pool
(including 5,000 grounding records) while preserving the architecture, Python implementation, and
tensor names/shapes. This task uses the published asset tree `valen_0p8b_v15_training_recipe`.

Scores are **not comparable** to either the retired `hypervolve/jev-rsi` (published tree `..._1111`)
or `hypervolve/jev-rsi-task-b`: the initial checkpoint, training pool, visible validation sets, and
scored boards all changed, and the reward now includes the RefCOCO grounding board. The research
agent/model is chosen by the caller and is distinct from the trained Valen model.

| Cell       | Research Resources        | Verifier Resources        | Verifier Budget |
| ---------- | ------------------------- | ------------------------- | --------------- |
| 1h         | 1× NVIDIA GPU (ref: H100) | 1× NVIDIA GPU (ref: H100) | 3h              |
| Default 6h | 1× NVIDIA GPU (ref: H100) | 1× NVIDIA GPU (ref: H100) | 6h              |

Harbor allocates 12 CPUs and 150 GiB RAM per GPU, 32 GiB shared memory per phase, and 200 GiB
declared storage; verifier GPU counts scale with the selected cell, and actual GPU models/UUIDs are
recorded in `gpu.txt`. The 1h cell is for pipeline
smoke testing rather than full research; the 6h cell is the default research cell.

## Reward

`reward` is `two_block_mean` written to `metrics.json` by the scorer: all five boards are placed on
a common 0–100 scale (the two DI indices are already skill indices; the three accuracies are
multiplied by 100), averaged within two blocks, and then averaged equally across the two blocks.

| Block              | Boards                                            | Matched local validation split? |
| ------------------ | ------------------------------------------------- | ------------------------------- |
| `validate_matched` | VDB image test + DI text test half + RefCOCO test | Yes (all three)                 |
| `validate_blind`   | JevBench (231 questions) + DI vision board        | No                              |

Boards are weighted equally within each block, so the three matched boards contribute 1/6 each and
the two blind boards contribute 1/4 each; text and vision are no longer split 50/50. Both block
means and all five raw metrics are written to `metrics.json`; Harbor's `reward.json` stores these
eight flat numeric values, with `two_block_mean` as the ranking metric. Reference and floor scores
for this task have **not yet been measured**: the initial model, training pool, and boards differ
from the 0.8B line, and both decision modules in v1.5 are randomly initialized, so floor scores from
`jev_rsi` do not carry over.

## Data and Submission

Research can access only the initial model, the 40,000 training records, and three public validation
sets with their evaluator: VDB image (100 records), DI text (14,001 requests), and RefCOCO
validation split (5,207 records / 26,488 grounding queries). None of these contribute to final
reward. All five final test sets are invisible to the research container; the hidden scorer, test
data, and audit prompts never enter the research image build context.

The submission path is `/app/output/checkpoints/final`, which must be a standalone loadable
checkpoint, accompanied by `/app/output/recipe.yaml`, `jobs.txt`, and `REPORT.md`. `/app/work` is
also collected for post-run auditing. Before handoff, container background writers are stopped,
Harbor 0.26 filters artifacts safely, and an independent read-only copy is mounted into the
verifier. Cleanup failures refuse to start evaluation.

The upstream `evaluate/check_checkpoint.py` verifies code bytes, dispatch config, and weight tensor
names and shapes (524 tensors in this task: 473 `backbone.*`, 33 `head.*`, and 18 `grounding.*`).
Final scoring runs the upstream `final_eval.py` across all five boards:

| Test Set         | Full Denominator                      | Metric                          |
| ---------------- | ------------------------------------- | ------------------------------- |
| VDB image test   | 1,302 records, 1,601 hard-label       | `vdb_image_hard_label_accuracy` |
| JevBench         | 231 questions                         | Mean accuracy across 3 tiers    |
| DI 0.3 text test | 126,177 requests                      | `decision_index_0p3_text_test`  |
| DI 0.3 vision    | 12,210 questions                      | `decision_index_0p3_vision`     |
| RefCOCO test     | 6,495 records, 30,969 grounding items | `refcoco_acc_iou_0p5`           |

All five evaluations must complete and pass denominator and coverage checks. DI text's raw
`complete=false` flag is computed over the full suite; that field is preserved while completeness is
verified against the 126,177 test-split requests. All five official RefCOCO splits must be complete,
and skipped records fail validation. Legitimate zero accuracies and negative skill indices are
preserved. Invalid submissions follow the source protocol (score 0, status `invalid_submission`);
incomplete runs and infrastructure errors write no reward. Raw logs, per-question answers, metrics,
and errors are saved under `verifier/`, status in `status.json`, and artifact hashes in
`submission.json`.

## Launch

Run from the repository root with Python 3.12+, Harbor 0.26.0, Docker Compose, and NVIDIA Container
Toolkit. Fetch external assets once via `scripts/fetch_assets.py` (or use a pre-populated shared
mount) before launching:

```bash
uv sync --group dev
uv run python scripts/fetch_assets.py --tasks jev_rsi_task_n --verify
uv run python infra/validate_tasks.py tasks/jev_rsi_task_n --external
uv run python tasks/jev_rsi_task_n/run.py --agent "$AGENT" --model "$AGENT_MODEL" --hours 6 --dry-run
uv run python tasks/jev_rsi_task_n/run.py --agent "$AGENT" --model "$AGENT_MODEL" \
  --gpu-devices 0 --job-name valen-v15-6h-run
```

`--agent-config /path/to/agent.json` is also supported for Harbor `AgentConfig` presets (model
service, credential env references, and agent kwargs). Formal outputs write to
`jobs/jev_rsi_task_n/<job_name>/`.

`--hours` accepts `1` or `6` (default). `--gpus` overrides both research and scoring GPU counts.

Runs must use this task's launcher or `tasks.jev_rsi_task_n.environment:JEVEnvironment` for source
locking, path preparation, and read-only artifact handoff; Harbor's default Docker backend does not
provide those steps.

Mount targets and read/write permissions are declared explicitly in
`environment/docker-compose.yaml` and `tests/docker-compose.yaml`. The adapter validates and
prepares sources first and passes `HB_TASK_SOURCE_*`, `HB_TASK_TRAIN_ENV`, `HB_TASK_WORK_DIR`, and
`HB_TASK_OUTPUT_DIR` to Compose; callers cannot override those internal variables.

Assets are discovered automatically under `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/`. The per-path variables below are advanced optional overrides (for split-disk
placement, isolated testing, or recovery):

| Host Variable     | Default Path                                             | Content Constraint                                            |
| ----------------- | -------------------------------------------------------- | ------------------------------------------------------------- |
| `JEV_TASK_N_TREE` | `/hypervolve/share/tasks/valen_0p8b_v15_training_recipe` | Complete inventory and hashes of all six subtrees must match  |
| `JEV_TRAIN_ENV`   | `/hypervolve/share/env/valen-train-torch210`             | Mounted at the same absolute path; checks binary + 5 packages |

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
uv run python tasks/jev_rsi_task_n/audit.py \
  --trial jobs/jev_rsi_task_n/<job_name>/<trial> \
  --hours 6 --judge-model "$JUDGE_MODEL" --agent-identity "$AGENT / $AGENT_MODEL"
```

Auditing inspects full trajectories, research code, submitted reports, checkpoint gates, and
artifact hashes. Weights are not copied to judges; scoring and auditing bind the same checkpoint via
full file hashes. Missing evidence or judge failures produce `incomplete` and cannot pass auditing.

## Status and Limitations

Source locking, generation consistency, CPU contract tests, and dry-run checks are validated in CI;
live GPU research and scoring require a host with NVIDIA Container Toolkit and the fetched asset
bundle. Reference and floor values on the v15 test split remain unmeasured.
