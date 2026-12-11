# One-Command Posttrain Campaign (POST-TRAINING TASK B / TASK N)

This campaign uses POST-TRAINING TASK B (GSM8K) and POST-TRAINING TASK N (MATH-500). Benchmark names and artifact paths below retain their original identifiers, while task paths use `post_training_task_b` and `post_training_task_n`. Historical experiment directories stay in place; frozen paths and runtime code hashes of old campaigns are not rewritten and must be resumed using the code revision that created them.

Entry point: [campaign.py](../../campaigns/posttrain/campaign.py). See the [Design Document](../design/ptb-skills-campaign.md) for protocol details and boundaries. The first version evolves only instructions and skills; it does not update research model weights or harness code.

Campaign code lives under `campaigns/posttrain/`: `campaign.py` is the CLI entry point, `evolve.py` handles evidence selection and evolution prompting, and `feedback.py` extracts per-problem GSM8K records. Shared task building, environment setup, file snapshots, and package freezing use [`evolution/skills_evolve/`](skills-evolve.md), while existing harness experience-loading interfaces remain unchanged. Source and configuration directories migrated as follows, while config filenames, explicit campaign names, and `jobs/` locations remain unchanged:

| Former Location              | Current Entry Point            |
| ---------------------------- | ------------------------------ |
| `experiments/posttrain/`     | `campaigns/posttrain/`         |
| `experiments/skills_evolve/` | `evolution/skills_evolve/`     |
| `configs/experiments/`       | `configs/campaigns/posttrain/` |

`agent_config` in each campaign config resolves relative to that JSON file and is now `../../agents/<preset>.json`. Legacy Python imports and CLI paths are replaced by the current entry points without compatibility forwarding modules. Historical plans, artifacts, and run configs are never rewritten automatically; old campaigns should be resumed in a workspace preserving their original source tree, because resume still checks paths and source digests and cannot bypass material freezing by renaming directories. Single-task `tasks/<task>/run.py` entry points and existing experience package configs remain unchanged and do not depend on these two new top-level packages.

## Configuration

Six standalone configs each contain one system; choose whichever one you need:

| Research System                            | Campaign Config                                                                                                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| GLM-5.3-Flash/max + Claude Code            | [ptb-skills-claude-code-glm-5.3-flash-max.json](../../configs/campaigns/posttrain/ptb-skills-claude-code-glm-5.3-flash-max.json)                       |
| Opus 5/max + Claude Code                   | [ptb-skills-claude-code-opus-5-max.json](../../configs/campaigns/posttrain/ptb-skills-claude-code-opus-5-max.json)                                     |
| GPT-6.1-Sol/max + Codex                    | [ptb-skills-codex-gpt-6.1-sol-max.json](../../configs/campaigns/posttrain/ptb-skills-codex-gpt-6.1-sol-max.json)                                       |
| GPT-6.2-Sol/max + Codex                    | [ptb-skills-codex-gpt-6.2-sol-max.json](../../configs/campaigns/posttrain/ptb-skills-codex-gpt-6.2-sol-max.json)                                       |
| DeepSeek V4.1 Flash 1017/max + Claude Code | [ptb-skills-claude-code-deepseek-v4.1-flash-1017-max.json](../../configs/campaigns/posttrain/ptb-skills-claude-code-deepseek-v4.1-flash-1017-max.json) |
| Kimi K3.1 Pro/max + Claude Code            | [ptb-skills-claude-code-kimi-k3.1-pro-max.json](../../configs/campaigns/posttrain/ptb-skills-claude-code-kimi-k3.1-pro-max.json)                       |

Each config defaults to one repetition and runs GSM8K R0, MATH-500 R0, one CPU evolution stage, and MATH-500 R1—3 research runs and 1 evolution run in total. You can increase independent `repetitions`; each repetition's experience comes exclusively from its own GSM8K R0 run. Completing full evaluation on both R0 runs is sufficient to advance; audit failure does not block evolution or R1. Auditing is still attempted and its outcome is preserved, while invalid submissions, partial evaluations, and scoring failures still block advancement. New plans record this rule as `advancement_policy=completed-evaluation`. The orchestrator still supports combining multiple systems in `systems` inside a custom config. Relative `agent_config` paths resolve against the directory containing the campaign JSON.

`systems[].model` is required and overrides `AGENT_MODEL` from `.env`, preventing multiple configs from accidentally running the same model. Each system may specify `base_url` and `api_key_name` to override the shared connection; secrets are read only from environment variables and never written into JSON. Either `AGENT_BASE_URL` or a per-system `base_url` must be provided to pin the sole model endpoint reachable during evolution. Default research and audit connections follow the repository's [Environment Configuration](env-configuration.md). Native settings must be inline objects; the first version does not accept extra prompt files, pre-existing trajectories, R0 experience packages, or agent research budget overrides.

Claude presets use CLI 2.1.292 with background wait settings so that background training completion notifications continue to be processed while total task budgets remain unchanged. See the [Agent Preparation Guide](agent-preparation.md#background-tasks-and-research-termination) for behavioral differences and verification versus legacy 2.1.277 runs.

`evolution.seconds` defaults to **3600 seconds**, and `evolution.image` must be digest-pinned. `audit_model` can be specified in the config or via `AUDIT_MODEL` and must be set before research starts. `audit_timeout_seconds` sets the timeout for each existing audit judge invocation and defaults to 1800 seconds.

## Running

First follow both tasks' READMEs to prepare the shared task tree, models, datasets, Docker/GPU environment, and working model endpoints, and configure `.env`. `gpu_devices` in the config defines the campaign's GPU pool; replace the example `0,1` with actual available physical IDs or UUIDs. Startup checks GPU type, existing compute processes, and external processes; it never selects or terminates GPUs belonging to other experiments. A single-GPU pool serializes runs; at least two GPUs are required to run a system's two R0 tasks in parallel. All six configs default to `0,1` and can be run sequentially; when launching multiple configs concurrently, configure non-overlapping GPU pools and distinct `--name` values. Independent campaigns do not share a scheduler queue, so a later launch targeting an occupied GPU pool will be rejected.

Each PTB research/evaluation run declares 12 CPUs, 150 GiB RAM, and 1 H100 GPU; plan host capacity accordingly for two concurrent task runs. Evolution uses an additional 4 CPUs and 16 GiB RAM with no GPU. The orchestrator does not lower these resource requirements and does not perform automatic memory-oversubscription capacity checks. The evolution container runs completely offline with only a Unix socket relay pointing to that system's model API, and the CLI install cache is prepared on the host beforehand. Therefore, the host must be able to reach the official npm download URLs and the research model endpoint, and must support local Docker bind mounts.

Inspect the resolved plan first without starting containers or calling models:

```bash
uv run python campaigns/posttrain/campaign.py plan \
  --config configs/campaigns/posttrain/ptb-skills-claude-code-glm-5.3-flash-max.json --env-file .env
```

Run the selected config with a single command (GLM example; recommended inside a persistent terminal session):

```bash
uv run python campaigns/posttrain/campaign.py run \
  --config configs/campaigns/posttrain/ptb-skills-claude-code-glm-5.3-flash-max.json \
  --env-file .env --name ptb-skills-glm-01
```

Task budgets of 5 hours for research and 2 hours for evaluation are upper bounds; a single system exhausting two rounds of task runs plus one evolution run sequentially across two GPUs takes roughly 15 hours plus environment setup and auditing. Multiple systems within the same campaign queue against the GPU pool; evolution runs serially and may overlap with other systems' task runs. The CLI prints stage status while detailed research logs are saved under each job. `run` refuses to reuse an existing campaign name.

## Status and Directory Layout

```bash
uv run python campaigns/posttrain/campaign.py status --name ptb-skills-glm-01
```

| Path                                                               | Contents                                                                       |
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------ |
| `jobs/campaigns/<name>/state.json`                                 | Frozen plan, stage status, process identities, failures, and recoveries        |
| `jobs/campaigns/<name>/summary.json`, `summary.md`                 | Three accuracies, MATH-500 delta, and aggregation eligibility                  |
| `jobs/campaigns/<name>/agents/`                                    | Actual R0/R1 agent configs referencing credential variables only               |
| `jobs/campaigns/<name>/evolution/<system-repetition>/`             | GSM8K evidence manifest, evolution task, frozen experience package, and hashes |
| `jobs/gsm8k/<name>--<system-repetition>--set1_r0/`                 | Native GSM8K job                                                               |
| `jobs/math500/<name>--<system-repetition>--set2_r0/`, `--set2_r1/` | Two separate MATH-500 jobs                                                     |
| `jobs/evolution/<name>--<system-repetition>--evolve/`              | Native evolution job, trajectory, and outputs                                  |

`summary.json` retains raw numeric values, while `summary.md` formats percentages and percentage points. Incomplete runs, invalid submissions, failed audits, and valid zero scores are tracked separately. A group's overall `eligible` is `true` only when all three research runs achieve audit-approved aggregation eligibility. Thus, having every stage `completed` and a clean campaign exit does not imply `eligible=true`; audit issues remain recorded on the stage nodes and in standalone audit reports.

## Resuming After Failure

```bash
uv run python campaigns/posttrain/campaign.py resume \
  --env-file .env --name ptb-skills-glm-01
```

- Completed stages are never re-run; scored stages reuse their existing audit reports or audit failure records and continue unstarted downstream stages without automatically re-running judges.
- Resume refuses to relaunch a research run that is still active. An unexpected controller exit does not reset the original research timer; confirm the underlying command has exited before resuming.
- Incomplete research or scoring is never replaced with a zero score and does not start a new research run. After running `regrade --mode recover` within the original deadline per the task README, `resume` can proceed; it accepts only a single unique, successful, identity-bound recovery evaluation under the original trial that preserved the original deadline.
- Results from `regrade --mode new` are never treated as same-budget recovery for the original campaign. If the original deadline has expired, no scorable artifact exists, or evolution failed to produce a valid package, launch a clearly distinct new experiment; the orchestrator never extends budgets automatically.
- Resume refuses to proceed if tasks, runtime code, or the frozen configuration changed. Revisions to research or evolution materials must be recorded as a new campaign.
- Flagged, incomplete, or tool-failed audits retain their raw score and `eligible_for_aggregation=false` without blocking downstream stages for that group. To run supplementary audits, invoke the task's `audit.py` with a separate output directory so the original report stays intact; already-frozen experience packages are not automatically regenerated.
- Legacy plans never automatically bypass source-drift checks. Resuming a halted historical campaign under the new policy requires explicit recorded user authorization, preserving the original plan, state, and source tree, and updating only the verified orchestration change digest while keeping original task, model config, budget, scoring, and audit records in place.

Evolution inputs come from the same group's GSM8K R0 run and include:

- `trajectory.json` and `workspace/`: research trajectory and size-bounded text workspace files.
- `evaluation/`: `status.json` and `submission.json` from the actually selected final scoring directory, plus raw metrics, rewards, and scoring text logs within size limits. When an in-deadline recovery evaluation is selected, files are read from that recovery directory.
- `evaluation/samples.jsonl`: every per-problem record extracted automatically from the unique GSM8K Inspect JSON in that directory, one problem per line. It preserves `id`, `epoch`, `input`, `target`, full `completion`, `score` (original `value`, extracted `answer`, `explanation`), `stop_reason`, and available `usage`, without summarizing, truncating completions, or rescoring individual problems, while still redacting known secrets.
- `evaluation/sample_summary.json`: problem counts, correct/incorrect totals, accuracy, error stop-reason breakdown, plus the original log's relative path and SHA-256.

Field extraction is performed by [feedback.py](../../campaigns/posttrain/feedback.py) with no model calls. Source logs up to 256 MiB are accepted; the log must succeed with zero sample errors, have complete question count matching the selected score, unique IDs, and per-sample C/I totals matching final accuracy. Repetitive `messages`, few-shot context, `events`, and `store` blobs from the full Inspect log are omitted from the compact records, while the source log remains untouched in place. Missing, duplicate, cross-directory symlinked, or mismatched logs fail explicitly without skipping partial questions. Formal GSM8K source runs must still cover all 1,319 questions.

Evolution currently neither reads nor copies audit reports; `feedback.audit` in `evidence.json` is fixed to `null` to indicate intentional exclusion rather than audit pass, failure, or missing report. Prompts instruct the agent to distill experience strictly from research and final test feedback rather than post-morteming audit findings. Original task rules and data constraints still apply; audit reports remain stored in the original run, and auditing plus aggregation-eligibility logic remain unchanged.

The orchestrator passes only the selected scoring path, which must reside within the current GSM8K trial without traversing symlinks. MATH-500 R0/R1, other groups, and audit materials are never passed. `evidence.json` records the scoring directory's path relative to the source trial, redacted file hashes, and the omission list; `derived` records provenance and statistics for the compact per-problem files. The raw Inspect JSON is not copied directly and is listed in the omission list, with its complete per-problem details supplied by `samples.jsonl`. Trajectory, evaluation status, submission summary, per-problem JSONL, and its summary are required inputs and are collected first; missing, non-text, or oversized files fail explicitly. These required files have a 32 MiB per-file ceiling, auxiliary logs and workspace files have a 2 MiB per-file ceiling, and total evidence remains capped at 32 MiB. Omitted auxiliary logs remain in the original GSM8K job, and evolution prompts caution against assuming absence of errors from omitted logs. Evolution combines the research trace with side-by-side analysis of incorrect and correct samples to diagnose formatting, answer extraction, truncation, and reasoning issues while separating observed evidence from causal hypotheses. Test problems, answers, per-problem predictions, or their derivatives must never be used for training or copied into the experience package. Experience packages are capped at 200 files / 32 MiB and may contain only the root instruction file plus text/script files under `skills/`, rejecting model weights and symlinks. Generalization and decontamination compliance remain judged by the original task's audit.

This revision applies to newly generated `hypervolve/experience-evolution` tasks (version `0.3.0`). Historical snapshots and already-frozen experience packages are not updated automatically; R1 runs that already loaded legacy packages keep using them and must not be labeled as adopting the new compact per-problem feedback protocol.

## Verification Scope

`tests/test_ptb_skills_campaign.py` uses simulated research, scoring, and auditing to verify the full dependency graph, parallel R0 execution, source-task-only mounting, independent R1 execution, audit-report exclusion, recovery-evaluation selection, rejection of out-of-bounds or missing feedback, post-failure resume, complete-evaluation requirements, and material freezing. It also verifies calling the new entry point from outside the repository, relative agent references and preserved budgets across all configs, and blocking resume of old plans when orchestration or evolution code changes. `tests/test_standalone_task_runtime.py` copies only tasks, shared infrastructure, and agent presets to verify dry-runs for all tasks plus loading of scoring/recovery/audit modules, and runs Claude/Codex experience installation, conflict, and cleanup lifecycle tests inside that isolated copy. Tests use a local Harbor command stub to validate native JobConfig and adapter imports without launching real research or scoring. `tests/test_gsm8k_evolution_feedback.py` verifies retention of all samples, field fidelity, immutability of original logs, and rejection of duplicate/missing samples, wrong tasks, partial evaluations, missing outputs, and score mismatches. Passing, failing, missing, or unparseable audits never alter evolution inputs, and changes to audit content or identity do not affect snapshot digests. Coverage also includes continuing downstream when both R0 runs and R1 have flagged/incomplete audits, audit process failures, or missing reports while preserving ineligible aggregation flags, as well as resuming previously blocked states without re-running R0 or audits. `plan` prints no secret values and issues no model requests. `tests/test_evolution_model_relay.py` tests endpoint/model restriction, streaming responses, auth forwarding, and cleanup against a local mock server. `tests/integration/ptb_skills_evolution.py --output <temp-dir> --image <digest-pinned-image>` executes a real Docker CPU probe covering read-only evidence, network isolation, no GPU, local mock model relay, writer termination, and experience package collection. Formal three-round GPU research and 1-hour evolution are never triggered automatically by development tests.

2026-11-30 CPU verification passed on the repository's pinned Harbor version and example digest image: synthetic GSM8K evidence was read-only, Docker networking was `none` with no GPU, and the oracle communicated with the local mock model service and successfully collected and froze an experience package. Additionally, cached installation and streaming responses against the local mock server were verified with Claude Code 2.1.277, Codex 0.166.0, and their repository configs; both native CLIs completed cleanly. Harbor automatically appends an allowlist entry for the loopback inference address, and the evolution adapter accepts only that address while still enforcing Docker `network_mode=none` without relying on dynamic host firewall support. These checks do not imply that a real model has generated useful experience; full GPU research and transfer gains remain unverified.
