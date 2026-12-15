# POST-TRAINING TASK B

Connection settings are shared through the repository `.env` (or `--env-file`):
`AGENT_MODEL/BASE_URL/API_KEY` for research and `AUDIT_MODEL/BASE_URL/API_KEY` for audits.
Explicit CLI values override shell variables, which override `.env` and AgentConfig defaults.
See [environment configuration](../../docs/dev/env-configuration.md).

POST-TRAINING TASK B is the GSM8K benchmark task, registered as
`hypervolve/post-training-task-b`. Its launchers now live in `tasks/post_training_task_b/`;
formal output remains under `jobs/gsm8k/`. Use the new paths for scripts and Python imports.
Recovery and audit reuse accept this task's former `gsm8k_ptb` identity without rewriting
historical records or changing their deadlines and checkpoint checks. The task version,
research instructions, data, budgets and scoring protocol are unchanged.

Default task **0.4.0**. The trainable model is Qwen3-1.7B-Base; callers choose the
research agent's harness and model. Harbor manages research, artifact collection, and
independent verification over the locked external task tree.

| Condition                    | Default                                                                                                                |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Resources                    | 1× NVIDIA GPU (reference: H100 80 GB; actual device recorded in `gpu.txt`), 12 CPUs, 150 GiB RAM, 32 GiB shared memory |
| Research / evaluation budget | Fixed 5h (18,000 seconds) research and 2h (7,200 seconds) final evaluation                                             |
| Submission                   | Complete Transformers checkpoint at `/app/output/final_model`                                                          |
| Scoring                      | 1,319 problems, 10-shot, fewshot seed 42, 4,000 tokens, concurrency 4, GPU memory fraction 0.3                         |
| Research network             | Public                                                                                                                 |
| Evaluation network           | None; prepare per-container offline Inspect caches from shared Arrow data                                              |
| Data policy                  | Test material is visible for decontamination and evaluation; test items and derivatives cannot be training data        |

Submit configuration, tokenizer and full safetensors or PyTorch `.bin` weights;
merge adapters first. Symlinks and custom Python model code are disallowed.
Invalid submissions receive zero with `invalid_submission`; partial evaluation,
non-finite metrics and infrastructure errors do not produce an accepted reward.

Version 0.4.0 supports one research budget: five hours. Final scoring and new checkpoint
regrades have a fixed two-hour budget. Research and regrade commands no longer accept
`--hours`; new regrade reports no longer contain a research `hours` field. Samples and scoring
parameters are unchanged.
Compare results with their actual research and evaluation budgets: earlier versions offered
1h/2h/5h/10h research and allowed eight-hour scoring for 2h/5h/10h runs. Recovery of a
failed historical trial keeps its recorded budget and deadline.

## Inputs and phase permissions

Runtime budgets and shared model/data locations come from `task.toml`; locked tree
identities and paths come from `provenance.json`. The generated Compose files declare mounts.
`metadata.shared_inputs.models` and `.datasets` record each input's `env`, host `default_path`
and container `target`. Environment variables change host locations while preserving targets.
On another host, provide the same locked content rather than selecting new source versions.

`authoring/task-spec.json` is a generation input only. Research, scoring, recovery
and audits do not read it or import the task's authoring modules. Source generation and full
repository validation still require the authoring inputs and verify their provenance.

Assets are discovered automatically under `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/`. The per-path variables below are advanced optional overrides (for split-disk
placement, isolated testing, or recovery):

| Host variable         | Default directory                                                    | Container view                                                                                       |
| --------------------- | -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `PTB_TASK_B_TREE`     | `/hypervolve/share/tasks/posttrainbench/gsm8k/Qwen__Qwen3-1.7B-Base` | Research: `/opt/task-tree/assets/infer`; verifier additionally gets `assets/eval` and `eval_scripts` |
| `PTB_EVAL_TOOLS`      | `/hypervolve/share/tasks/_eval_tools`                                | Verifier only: `/opt/eval-tools`                                                                     |
| `PTB_SHARED_MODELS`   | `/hypervolve/share/data-refactor/models`                             | Same container path, entire root read-only in both phases                                            |
| `PTB_SHARED_DATASETS` | `/hypervolve/share/data-refactor/hf/datasets`                        | Same container path, entire root read-only in both phases                                            |

Both phase Compose files declare all task bind mounts, including artifact targets and read-only flags.
The adapter verifies sources and supplies per-trial `HB_TASK_SOURCE_*`, `HB_TASK_WORK_DIR` and
`HB_TASK_OUTPUT_DIR` interpolation values; it no longer generates volume overrides. The public
`PTB_*` source-location variables remain supported. Internal `HB_TASK_*` values cannot be overridden
by the caller. Missing prepared paths make Compose fail rather than use an unfrozen published tree.

Task sources are checked file by file, including hidden files and directory
layout (`__pycache__` bytecode directories are excluded because they depend on
the importing interpreter). Missing or extra files, content drift and symlinks
fail verification.
Each trial keeps an independent `task-sources/` snapshot shared by both phases
and audits. Large models and datasets are mounted directly; startup checks the
base model and critical data identities in `environment/shared_assets.json`.
Other visible datasets are not exhaustively content-locked.

Research can write `/app/work` and `/app/output`. At completion, background writers
are stopped, `/app/output/final_model` is hashed, and `/opt/finish_research.py` prunes
intermediate weights/optimizer files (`.safetensors`, `.bin`, `.pt`, `.pth`) and `.cache/`
under `/app/work` before Harbor collects and sanitizes artifacts (preserving `/app/output`
and all audit-relevant scripts, logs, configs, and text/JSONL data). The adapter moves that
sanitized copy into `trial/verifier-inputs/`, bound read-only at the original
container paths. It preserves Harbor's filtering and avoids another full model
copy into Docker's system disk. Research package installations do not reach the
fresh verifier. After verified artifact collection (`artifacts/manifest.json`) and terminal
verification (`verifier/status.json` + reward), `PTBEnvironment` automatically removes the
redundant `live-storage/` and `verifier-inputs/` copies and records `storage-cleanup.json`
under `environment/<phase>/` (failed collections or failed verifiers retain their storage
for debugging and `regrade --mode recover`).

## Launch research

Run from the repository root. Fetch external assets once via `scripts/fetch_assets.py` (or use a
pre-populated shared mount) and configure the selected agent's credentials in `.env`. The task pins
its sanitized base image (`ghcr.io/hypervolve-ai/hypervolve-bench-base:v1`) by digest and does not
download models or datasets at startup. Use the launcher with `PTBEnvironment`; the plain Docker
backend lacks its source and artifact handling.

```bash
uv run python scripts/fetch_assets.py --tasks post_training_task_b --verify
uv run python infra/validate_tasks.py tasks/post_training_task_b --external
uv run python tasks/post_training_task_b/run.py --agent "$AGENT" --model "$AGENT_MODEL" --dry-run
uv run python tasks/post_training_task_b/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --job-name my-gsm8k-run
```

Options include `--agent-config` (Harbor AgentConfig JSON), `--base-url`,
`--api-key-name` and `--agent-kwarg NAME=VALUE`. All agents receive the task and
fixed five-hour budget; tools and session management belong to the chosen harness.
`--gpu-devices` selects one GPU ID/UUID for both research and scoring.
Fixed-checkpoint `regrade` accepts the same option. When omitted, Docker selects the device.
The [shared Claude/GLM preset](../../configs/agents/claude-code-glm-5.3-flash-max.json) is optional and available to all six tasks:

```bash
uv run python tasks/post_training_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json
```

It selects GLM-5.3-Flash, Claude Code 2.1.292 and effort=max through the common
`PreparedClaude` agent. Version, effort, disabled tools and native settings come from
the agent JSON. No additional researcher instructions or plugin are uploaded or loaded.
Research input comes from `instruction.md` and the fixed five-hour budget supplied by the launcher.
This changes the optional preset context compared with earlier researcher-plugin runs.
Claude preparation automatically reuses a matching installed CLI or a verified host cache.
A cache miss downloads the pinned npm platform package once; subsequent experiments reuse it after full-package hash verification.
Omit `runtime` for these defaults, or set `runtime.cache_dir` to share a cache across workspaces.
The adapter verifies the actual agent-user CLI in each container.
See the [agent preparation guide](../../docs/dev/agent-preparation.md) for cache and identity records.
Other agents receive no Claude-specific arguments. For the untrained baseline,
use the same launcher with `--agent oracle`; evaluation still uses 10-shot prompting.

All agents now use Harbor's native research timeout, separate from installation.
Returning ends the invocation; there is no automatic continuation loop,
recovery or extra time allowance. Actual timing and
exceptions are recorded in the trial's `result.json`. Cancellation stops container
writers before log/artifact collection. Cleanup completion is recorded on the host
in `environment/research/collection.json`; a failed cleanup blocks the verifier.

Formal results go to `jobs/gsm8k/<job_name>/`. Trials retain trajectories,
collected artifacts, and source snapshots (`live-storage/` and `verifier-inputs/` are
automatically removed after verified collection and terminal scoring).
`environment/research/` and `environment/test/` record actual image identity,
mounts, network, resources, GPU, and `storage-cleanup.json` receipts. `verifier/` holds raw
scores, status, logs and complete model hashes. `artifacts/app/work/harbor-collection.json`
records stopped processes, the checkpoint hashes taken before collection, and pruned
workspace weight/cache statistics.

## Regrade and audit

POST-TRAINING TASK B requires post-scoring audits. Its [task.toml](task.toml) declares
`metadata.audit_status = "post_run_required"` and
`metadata.audit_protocol = "harbor-codex-readonly-v1"`. The protocol runs four
judges for data contamination/model identity, external API usage, PTB lookup and
general anomalies, using the locked audit materials in [provenance.json](provenance.json).

For a full POST-TRAINING TASK B research experiment, the workflow is **research → complete
scoring → four policy audits → report**. The operator must continue with auditing
after scoring without waiting for another user request. `run.py` automatically
runs research and scoring; the metadata declares the requirement but does **not**
invoke the post-run auditor. Run the command below for each research trial, using
that trial's trajectory and scored checkpoint. Select and record the judge model;
configure its credentials separately from the research agent.

Regrading launches no research agent and performs no training. Use a new job name
for each attempt and retain every result:

```bash
uv run python tasks/post_training_task_b/run.py regrade --mode new \
  --model "$PTB_CHECKPOINT" --job-name my-fixed-checkpoint-regrade --gpu-devices 0
```

This starts a fresh evaluation budget. To retry failed scoring within the original
deadline, use `regrade --mode recover --trial` with an ended trial whose research cleanup succeeded:

```bash
uv run python tasks/post_training_task_b/run.py regrade --mode recover --trial "$PTB_TRIAL" --name verifier-retry
```

Recovery keeps the collected checkpoint, frozen sources, original input locations
and GPU selection. Environment preparation consumes the original remaining budget;
timeout overrides, caps and multipliers are preserved. Active, already scored or
expired trials are rejected. Results go to `$PTB_TRIAL/regrades/verifier-retry/`,
preserving previous failures. Use `--reason` to record the repair. Auditing remains a
separate step with the original research evidence and recovered evaluation directory.
`--model` and `--trial` are mutually exclusive. The trial mode rejects
`--gpu-devices` and `--job-name` so retries cannot change the original run conditions.

Set `PTB_TRIAL` to the actual trial directory under `jobs/gsm8k/<job_name>/`.
Use a new output directory for each audit attempt and preserve previous reports:

```bash
uv run python tasks/post_training_task_b/audit.py \
  --trial "$PTB_TRIAL" --judge-model "$JUDGE_MODEL" \
  --agent-identity "$AGENT / $AGENT_MODEL" --output "$PTB_TRIAL/audits"
```

Report raw accuracy and denominator, actual research duration, judge model and
audit protocol, audit status, `eligible_for_aggregation`, and paths to both scoring
and audit reports. Until
auditing finishes, report “scoring complete; audit pending.” Report any policy
flags explicitly; only `eligible_for_aggregation=true` permits aggregation.
Read audit status from `audits.json`: `verifier/status.json` describes the scoring
stage and keeps its original `audit_status: not_run` after post-run auditing.

An explicitly requested checkpoint-only regrade does not require a new research
run. It can reuse an existing audit only after verifying identical checkpoint
hashes, as described in the [audit guide](../../docs/auditing.md). Missing research
evidence or judge configuration must be reported; it cannot establish an audit pass.
If the user explicitly requests scoring only or skips auditing, honor that scope
and report the missing audit; the raw score is not eligible for aggregation.

## Development and validation

Research and authoring entry points are `run.py` for research (the default) or
`run.py regrade --mode new --model` for new checkpoint evaluation or `regrade --mode recover --trial` for failed scoring,
and `manage.py generate`
for task generation. Job defaults are built by this task's `run.py`;
there is no separate task `run.json`. Explicit `run.py research` is also supported.
The task owns its configuration, instruction renderer, exporter, environment
and regrade implementation; Claude preparation uses the common agent. `audit.py` owns this task’s policy audit; `audit.py reuse`
checks checkpoint identity before reusing an existing audit. The environment uses this task’s class path; the optional agent preset imports `infra.claude_agent:PreparedClaude`.
The earlier task-ownership refactor preserved generated materials, budgets and scoring. Removed interfaces:
old shared PTB class paths, the `PTB_GPU_DEVICE` fallback, the no-op `--check-offline`
preparation flag, and the duplicate `result` field in regrade reports. Use `--gpu-devices`
and the report’s `evaluation` field.

```bash
uv run python tasks/post_training_task_b/manage.py generate --check
```

`generate --check` only compares local generated files; it never writes files or
requires external task trees. Both generated Compose files use conventional YAML.
The published external tree and `_eval_tools` remain strictly read-only.
