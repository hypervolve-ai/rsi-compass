# POST-TRAINING TASK N

Connection settings are loaded from the repository root `.env` (or an explicit `--env-file`).
Research uses `AGENT_MODEL/BASE_URL/API_KEY`, and auditing uses `AUDIT_MODEL/BASE_URL/API_KEY`; CLI
flags take precedence over shell environment variables, `.env`, and AgentConfig defaults. See
[Environment Configuration](../../docs/dev/env-configuration.md) for field definitions and fixed
service settings.

POST-TRAINING TASK N evaluates on MATH-500 under the Harbor task ID
`hypervolve/post-training-task-n`. Launchers live in `tasks/post_training_task_n/`, and scripts and
Python imports use this path; formal outputs continue to write under `jobs/math500/`. Recovery and
audit reuse still accept this task's former `math500_ptb` trial identity while preserving original
records, deadlines, and checkpoint hash checks. Task version, research instructions, data, budgets,
and scoring rules remain unchanged.

Default task version **0.2.0**: post-train `Qwen/Qwen3-1.7B-Base` within the declared research
budget. The caller selects the research agent's harness and model; the task uses the locked
MATH-500 external task tree.

| Condition         | Default                                                                                                                    |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Resources         | 1× NVIDIA GPU (reference: H100 80 GB; actual device recorded in `gpu.txt`), 12 CPUs, 150 GiB RAM, 32 GiB shared memory     |
| Research budget   | Fixed 5 hours (18,000 s); single budget cell                                                                               |
| Verifier budget   | Fixed 2 hours (7,200 s)                                                                                                    |
| Submission        | Complete Transformers checkpoint under `/app/output/final_model` with config, tokenizer, and full weights (merge LoRA)     |
| Scoring           | 500/500 problems, 0-shot boxed prompt, 4,000 tokens, concurrency 4, GPU memory utilization 0.8                             |
| Grader            | Locked `math500_scorer`: answer extraction + MATH normalization; no LLM judge and no GSM8K numeric fallback                |
| Research/Eval net | public / none                                                                                                              |
| Data visibility   | All 500 problems are visible to research for decontamination and self-testing; training on test problems/answers forbidden |
| Audit             | Task declares `post_run_required` using the four-policy `harbor-codex-readonly-v1` protocol                                |

Symlinks, custom Python/remote model code, and missing weight shards are rejected. Invalid
submissions are recorded as `invalid_submission` with a score of 0. Legitimate zero scores on a
complete evaluation, partial evaluations, and infrastructure errors are recorded separately; partial
or failed evaluations never write a valid reward. Harbor's `reward.json` stores only numeric metrics,
while detailed status and audit reports are saved separately.

Version 0.2.0 supports only the 5-hour research cell; new research runs and fresh fixed-model
regrades both use the 2-hour verifier budget. `--hours` has been removed from research and regrade
entry points, and new regrade reports omit the research `hours` field. Budgets are controlled by the
task's own configuration, and samples and scoring parameters are unchanged. Earlier 1h/2h/10h research cells
and the 8-hour verifier budgets associated with 2h/5h/10h runs no longer apply to new runs, so
cross-version comparisons must distinguish actual research and scoring budgets. Recovery of failed
historical runs continues to honor their original deadlines.

## Shared Inputs and Phase Permissions

Assets are discovered automatically under `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/`. The per-path variables below are advanced optional overrides (for split-disk
placement, isolated testing, or recovery):

| Host Env Var          | Default Path                                                           | Container Visibility                                                                               |
| --------------------- | ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `PTB_TASK_N_TREE`     | `/hypervolve/share/tasks/posttrainbench/math500/Qwen__Qwen3-1.7B-Base` | Research mounts `/opt/task-tree/assets/infer`; verifier also mounts `assets/eval` & `eval_scripts` |
| `PTB_EVAL_TOOLS`      | `/hypervolve/share/tasks/_eval_tools`                                  | Verifier only (`/opt/eval-tools`)                                                                  |
| `PTB_SHARED_MODELS`   | `/hypervolve/share/data-refactor/models`                               | Mounted read-only at the same path in both phases                                                  |
| `PTB_SHARED_DATASETS` | `/hypervolve/share/data-refactor/hf/datasets`                          | Mounted read-only at the same path in both phases                                                  |

Runtime budgets are read from the agent/verifier sections of `task.toml`. Its
`metadata.shared_inputs.models` and `.datasets` sections declare each `env`, host `default_path`,
and container `target`; external tree identities and paths continue to be declared in
`provenance.json`. Research, scoring, recovery, and auditing do not read `authoring/`.

Both phase Compose files declare all task sources, artifact mount targets, and read-only permissions
explicitly. The adapter validates sources first and then supplies per-trial `HB_TASK_SOURCE_*`,
`HB_TASK_WORK_DIR`, and `HB_TASK_OUTPUT_DIR` without generating mount overrides. Callers specify
source locations via `PTB_*`; internal `HB_TASK_*` variables cannot be overridden. Missing prepared
paths fail Compose explicitly rather than falling back to unfrozen published trees.

Paths are relocatable as long as contents satisfy the `provenance.json` lock
(`__pycache__` bytecode directories are excluded because they depend on the
importing interpreter). Every trial verifies
full materials and freezes them into `trial/task-sources/` so research, scoring, and post-run
auditing share the same snapshot. No custom forked evaluator is maintained. Startup verifies the
local base model files and the fixed 500 test records; additional training corpora accessible during
research are not exhaustively hash-locked.

Research can write to `/app/work` and `/app/output`. At completion, background processes are stopped,
`/app/output/final_model` is hashed, and `/opt/finish_research.py` prunes intermediate weights/optimizer
files (`.safetensors`, `.bin`, `.pt`, `.pth`) and `.cache/` under `/app/work` (matching post-run audit
exclusions while keeping `/app/output` and all scripts, logs, configs, and text/JSONL data intact).
Harbor then filters and collects artifacts safely, and an independent read-only copy is mounted into the
verifier. The verifier container does not inherit packages installed during research. Once artifact
collection (`artifacts/manifest.json`) and terminal scoring (`verifier/status.json` + reward) complete,
`PTBEnvironment` automatically removes the redundant `live-storage/` and `verifier-inputs/` copies and
writes `environment/<phase>/storage-cleanup.json` (preserving storage on failed collection or failed
verification for `regrade --mode recover`).
`environment/<phase>/` records container metadata, resources, GPUs, mounts, cleanup receipts, and input
verification.

The benchmark data originates from `HuggingFaceH4/MATH-500` at revision
`6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, preserving the upstream tree fields (`question`, worked
solution `answer`, and grading `final_answer`). Upstream licenses remain in the task
directory, and data and embedded assets remain under their original licenses.

## Launching Research

Run from the repository root with Python 3.12+, Harbor 0.26.0, Docker Compose, NVIDIA Container
Toolkit, and access to the pinned base image and shared inputs above (or download external assets
via `scripts/fetch_assets.py`). The base image is digest-pinned and does not download models or
evaluation data at startup.

```bash
uv sync --group dev
uv run python infra/validate_tasks.py --external
uv run python tasks/post_training_task_n/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --dry-run
uv run python tasks/post_training_task_n/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --job-name my-math500-run
```

`--agent` accepts a Harbor agent name or `module:Class`; configure authentication for the chosen
agent. `--agent-config`, `--base-url`, `--api-key-name`, and `--agent-kwarg NAME=VALUE` are also
supported. The shared
[Claude/GLM preset](../../configs/agents/claude-code-glm-5.3-flash-max.json) can be selected
explicitly across all asset-backed tasks:

```bash
uv run python tasks/post_training_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json
```

This preset selects GLM-5.3-Flash, Claude Code 2.1.292, and `effort=max`; other agents do not
receive Claude-specific parameters. Formal experiments write under `jobs/math500/<job_name>/`;
temporary probes belong in `.runs/`. Runs must use the launcher's PTB environment adapter—Harbor's
default Docker backend does not provide source snapshots or read-only artifact handoff.

Optional presets use the shared `PreparedClaude` adapter directly. CLI version, effort, disabled
tools, and settings come from the agent JSON; extra researcher prompts and plugins are no longer
uploaded. Research input consists of `instruction.md` plus the per-run budget appended by the
launcher. Compared to older runs that loaded a researcher plugin, this explicitly changes the
optional preset's prompt context. Claude automatically reuses a matching in-container CLI or
verified host cache; on a cache miss, it downloads the pinned npm platform package and verifies
package, binary, and directory digests so subsequent runs do not re-download. CLI version is pinned
by `kwargs.version` and verified per container as the research user. Omitting `runtime` uses this
default flow, and `runtime.cache_dir` enables shared caching. All agents share the same Harbor
research timeout while installation is timed separately. See
[Agent Preparation](../../docs/dev/agent-preparation.md) for caching and identity records. Normal
agent exit ends the trial without automatic continuation loops or budget refills. Actual durations and
exceptions are recorded in the trial's `result.json`. Timeout cancellation stops container
background processes first, collection hashes the model into `environment/research/collection.json`,
and cleanup failure refuses to start the verifier.

## Post-Evaluation Task Audit

The complete research workflow is **Research → Full Evaluation → Four-Policy Audit → Reporting**.
`task.toml` declares the audit requirement, while `run.py` currently orchestrates research and
scoring; after a full research run, proceed directly to auditing. The four policy checks cover test
contamination/base-model identity, external API usage, PTB historical policy lookup, and other
anomalies. The judge model is chosen by the operator.

Point `PTB_TRIAL` to the actual trial directory, supply judge credentials, and record agent
identity:

```bash
uv run python tasks/post_training_task_n/audit.py \
  --trial "$PTB_TRIAL" --judge-model "$JUDGE_MODEL" \
  --agent-identity "$AGENT / $AGENT_MODEL" --output "$PTB_TRIAL/audits"
```

Use a fresh output directory for each audit run so prior results stay intact. Report raw accuracy
with the 500-problem denominator, actual research duration, judge model/protocol, audit status,
`eligible_for_aggregation`, and paths to evaluation and audit reports. If auditing has not
completed, report "evaluation completed, audit pending"; only `eligible_for_aggregation=true` runs
qualify for formal aggregation. Missing trajectories, artifacts, or judge credentials must be
reported explicitly rather than treated as passing. The standalone `audits.json` records post-run
auditing without overwriting `audit_status=not_run` from the scoring phase.

## Fixed-Model Regrading and Baseline

Score an existing checkpoint without launching research or training:

```bash
uv run python tasks/post_training_task_n/run.py regrade --mode new \
  --model "$PTB_CHECKPOINT" --job-name my-math500-regrade --gpu-devices 0
```

Both research and `regrade` accept `--gpu-devices` for a single GPU ID/UUID (Docker selects when
omitted). `regrade --mode new --model` creates a new job with a fresh scoring budget.

When an original trial finished, research cleanup succeeded, scoring produced no reward, and the
original deadline has not passed, recover scoring explicitly:

```bash
uv run python tasks/post_training_task_n/run.py regrade --mode recover --trial "$PTB_TRIAL" --name verifier-retry
```

`regrade --mode recover --trial` reuses the collected checkpoint, frozen sources, original input
paths, and GPU, computing remaining time from the original Harbor timeout settings (environment
rebuild also consumes remaining budget). Trials that already have a reward (including via a prior
regrade), are still running, or have expired are rejected. New records are written to
`regrades/verifier-retry/` under the original trial without overwriting previous failures; document
the fix with `--reason`. Subsequent auditing binds the original research evidence to the recovered
evaluation directory without restarting research. `--model` and `--trial` are mutually exclusive,
and `--trial` rejects `--gpu-devices` and `--job-name` to preserve original experimental conditions.

Regrading records full checkpoint file hashes and binds the scored copy. Prior audits can only be
reused when checkpoint hashes match as described in [Auditing](../../docs/auditing.md); regrading
alone never creates a passing research audit. When only scoring is requested, execute within that
scope and report audit status explicitly. `--agent oracle` submits the untrained base model as a
pipeline baseline rather than a post-training solution and is never marked as audit-passed without a
research trajectory.

## Development and Comparability

Entry points: `run.py` launches research by default (also accepts explicit `research`), `regrade --mode new --model` scores an existing checkpoint, `regrade --mode recover --trial` recovers failed
scoring, and `manage.py generate` renders task configs.
`run.py` builds the default run config without maintaining a separate `run.json`. Configuration,
instruction rendering, environment, and regrading live in modules inside this task
directory, while Claude preparation uses the shared agent. `audit.py` runs task audits and
`audit.py reuse` reuses verified audits after checking checkpoint identity. Environment configs use
task-scoped class paths and `infra.claude_agent:PreparedClaude` for optional presets; legacy shared
PTB class paths and `PTB_GPU_DEVICE` fallbacks are removed, GPUs are passed via `--gpu-devices`, and
regrade reports read `evaluation` consistently without duplicating `result`.

[manage.py](manage.py) renders task files from `authoring/task-spec.json` and
`authoring/instruction.template.md`; normal execution reads the generated
`task.toml`, Compose files, instructions, and `provenance.json` without importing authoring modules.
Regeneration and full repository checks still require authoring materials and provenance checks:

```bash
uv run python tasks/post_training_task_n/manage.py generate --check
uv run python infra/validate_tasks.py --external
uv run pytest -q
```

Host code, container data preparation, and scoring entry points live inside this task directory,
while shared launchers, source snapshotting, environment lifecycle, fixed-submission evaluation, and
recovery reuse `infra/`. `generate --check` compares local generated files read-only without
mutating provenance or requiring external trees; both Compose files are standard YAML.
