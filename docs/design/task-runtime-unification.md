# Task Runtime Infrastructure Unification Plan

Status: Shared mechanisms and task policies have been split; AgentConfig parsing, Claude preparation, and setup identity recording are implemented across all six asset-backed tasks.
Outer experience evolution across benchmark families is provided by the standalone [Skills Evolve layer](skills-evolve.md) (`evolution/skills_evolve/` and `evolution/families/`), while task entry points remain independent.
Updated: 2026-12-07. The task capability table below covers six tasks: POST-TRAINING TASK B / TASK N, JEV RSI Task B / Task N, DUALBRAIN HARNESS TASK B, and DUALBRAIN HARNESS TASK N.

This document is grounded in current source code and completed checks, distinguishing existing capabilities, intentionally retained boundaries, and follow-up work.
Installation methods or supervision scripts used in historical runs are not proof that current default entry points provide the same capabilities.
For implementation details, see [Shared Launch and Audit Dispatch](../dev/task-launcher-development.md), [Fixed-Artifact Regrading](../dev/shared-evaluation-development.md), and each task's README; capability coverage is governed by the table below and current entry points.

## 1. Goals and Dependency Direction

Unify cross-task execution mechanisms while allowing each task to define its own rules and defaults.
The research agent's model, harness, and installation method are run-time choices; the trained model, fixed model services invoked by an optimized harness, data visibility, resource budgets, submission contracts, scoring, and auditing protocols belong to the task definition.

```mermaid
flowchart LR
    U["Operator config and arguments"] --> T["Per-task run / regrade / audit"]
    T --> I["infra shared execution mechanisms"]
    T --> P["Task definitions, provenance records, and policies"]
    I --> H["Harbor / Docker / judge processes"]
    P --> R["Run records, scoring, and audit reports"]
    H --> R
```

- Tasks call `infra`, supplying rules through arguments, configs, and callbacks; `infra` never imports any concrete task package.
- `evolution/families/` invokes `evolution/skills_evolve/`; both `tasks` and `evolution` use `infra`. Single tasks and loading existing experience packages never depend back on `evolution`, and `evolution/skills_evolve/` never imports `tasks` or `evolution/families/`.
- Shared modules never hardcode benchmarks, models, GPU types, judge sets, or scoring metrics.
- Only mechanisms with genuine cross-task reuse value belong in `infra`; task-family host code shared by a Base/Near pair lives under `tasks/<family>_common/` (`post_training_common/`, `jev_rsi_common/`, `proteingym_common/`, `terminus2opt_common/`), keeping `infra` task-agnostic while preventing sibling tasks from importing each other. Container-side `environment/` and `tests/` materials remain task-owned and self-contained; we do not merge heterogeneous graders or audit policies merely to reduce duplicate lines.
- Normal research and native scoring continue to be orchestrated by Harbor; standalone regrading uses the existing shared runner. Outer evolution runs invoke Harbor independently via `evolution/families/<family>/evolve.py` without building a separate research or scoring execution system.
- Removed interfaces do not keep shims, aliases, or automatic conversions; callers, configs, tests, and docs are updated together. Historical jobs, failure records, and source snapshots stay in place without rewriting original evidence.

For related constraints, see [Task Format](../task-format.md) and [PTB Auditing Protocol](../auditing.md). Published task trees are always read-only.

## 2. Implemented Shared Capabilities

`infra/` currently contains thirteen Python modules fulfilling the following responsibilities:

| Module                                                   | Implemented Responsibilities                                                                                                                                                                                                                              | Provided by Each Task                                                                                                |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| [task_launcher.py](../../infra/task_launcher.py)         | Output directory validation, proxy variable references, pluggable `--env-import-path` / `--env-backend` / `--env-kwarg` override and class resolution, subprocess environment, and Harbor invocation                                                      | Default output dir, run config, task mixin path, budgets, resources, preflight checks, and dry-run choice            |
| [task_environment.py](../../infra/task_environment.py)   | Backend-agnostic `TaskEnvironmentMixin` lifecycle, `PhaseRuntimeSpec` (`RuntimeMount`, `GpuSpec`), `compose_task_environment` / `ComposedTaskEnvironment`, normalized `runtime-environment.json` receipts, and `TaskDockerEnvironment` Compose translator | Task mixins declaring phase sources, options, GPU/env/build specs, runtime checks, fixed services, and extra cleanup |
| [task_sources.py](../../infra/task_sources.py)           | File manifests, hash and executable-bit checks, and per-run source snapshots                                                                                                                                                                              | Source locations, manifests, visibility scope, and whether large inputs are copied                                   |
| [validate_tasks.py](../../infra/validate_tasks.py)       | Harbor task loading and provenance validation; optional external source checks                                                                                                                                                                            | Task package and source declarations                                                                                 |
| [gpu_selection.py](../../infra/gpu_selection.py)         | GPU ID/UUID format, count, and duplicate checks                                                                                                                                                                                                           | Legal counts, device selection, and per-phase resource rules                                                         |
| [evaluation.py](../../infra/evaluation.py)               | Submission copy, independent verifier, budgets, identity binding, reports, error evidence, and cleanup                                                                                                                                                    | Submission layout, identity algorithm, scoring budget, environment, result completeness, and prep callbacks          |
| [verifier_recovery.py](../../infra/verifier_recovery.py) | Original trial status and deadline checks, run-record reading, recovery execution, and regrade argument checks                                                                                                                                            | Budget tiers and defaults, submission subdirs, GPU subsets, environment options, and extra report fields             |
| [audit.py](../../infra/audit.py)                         | Trajectory rendering, parameterized evidence snapshots, hashing, verdict schema/validation, and Codex judge execution                                                                                                                                     | Judge set, prompts, evidence filters, budgets, and result aggregation rules                                          |
| [job_audit.py](../../infra/job_audit.py)                 | Batch invocation of task audit entry points, preserving exit codes and dispatch reports                                                                                                                                                                   | Whether to chain auditing, judge model/harness, auth preflight, and task-specific extra args                         |
| [agent_config.py](../../infra/agent_config.py)           | Unified research agent arguments, config overrides, and redacted provenance records                                                                                                                                                                       | Selected harness, model, service references, and final task constraints                                              |
| [agent_runtime.py](../../infra/agent_runtime.py)         | Install-source contracts, platform- and content-keyed file caches, locking, and atomic publishing                                                                                                                                                         | Source, version, hashes, and optional cache location                                                                 |
| [claude_agent.py](../../infra/claude_agent.py)           | Harbor Claude setup, actual-user CLI verification, and identity receipts                                                                                                                                                                                  | Task body and budgets remain in the task; no PTB researcher instructions injected                                    |
| [env_config.py](../../infra/env_config.py)               | Unified `.env` loading, invocation context, audit connection mapping, and temporary credential files                                                                                                                                                      | Task declares required fixed-service fields; client determines protocol                                              |

`gpu_selection.py` does not pick idle GPUs or provide exclusive locks. `evaluation.py` does not interpret benchmark-specific scores or run policy audits; task callbacks such as `validate_result` add completeness and metric validation.
`job_audit.py` reporting `completed` indicates only that dispatch succeeded and cannot substitute for each task's experiment-completion or aggregation-eligibility checks.

### 2.1 Task-Specific Dependencies Removed, Shared Runtime Conventions Remain

`infra` is currently cross-task infrastructure within this repository and remains subject to the following conventions:

- Uses Harbor 0.26.0 pinned in [pyproject.toml](../../pyproject.toml) along with its task, artifact handoff, and verifier interfaces.
- The shared Docker environment base class supports a single `main` service and two network modes (`public` / `no-network`); additional task-managed website resources are handled by each task's own environment code.
- Distinguishes phases via `environment/` and `tests/`, using `/app/work`, `/app/output`, and the standard trial artifact layout.
- The shared recovery module still carries checkpoint-oriented `--model` parameters and recovery flows; Web/Research reuse only the applicable status, deadline, and output-directory helpers while maintaining their own submission and service recovery logic.
- The shared judge runner currently targets the Codex read-only execution channel; this does not mean all execution modes such as Claude chunked auditing have been unified.

When a new task does not satisfy these conventions, extend the interface explicitly or maintain a task-local adapter instead of masking differences with defaults.

## 3. Current Integration Status of the Six Asset-Backed Tasks

All six tasks reuse the shared launcher, source management, and environment base class while maintaining their own `run.py` and `audit.py`.
All six tasks provide task-owned standalone regrade and failure-recovery entry points.

| Task                                                                       | Standalone Regrade & Failure Recovery                            | Post-Research Audit Handoff                                         | Audit and Aggregation Rules                                                                                                                                                      |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [POST-TRAINING TASK B](../../tasks/post_training_task_b/README.md)         | `new` uses `--model --job-name`; `recover` uses `--trial --name` | Launcher does not auto-audit; run this task's `audit.py` separately | Four Codex policy judges; eligible only with complete scoring, bound identity, complete audit, and zero flags                                                                    |
| [POST-TRAINING TASK N](../../tasks/post_training_task_n/README.md)         | Same as above, implemented by this task's `regrade.py`           | Launcher does not auto-audit; run this task's `audit.py` separately | Same PTB protocol; materials and benchmark context belong to this task                                                                                                           |
| [JEV RSI Task B](../../tasks/jev_rsi_task_b/README.md)                     | `new` uses `--model --job-name`; `recover` uses `--trial --name` | Launcher does not auto-audit; run this task's `audit.py` separately | Three Codex policy judges; preserves `objective` rule with objective scores and violation flags presented separately; experiment completion additionally requires complete audit |
| [JEV RSI Task N](../../tasks/jev_rsi_task_n/README.md)                     | `new` uses `--model --job-name`; `recover` uses `--trial --name` | Launcher does not auto-audit; run this task's `audit.py` separately | Three Codex policy judges; preserves `objective` rule with objective scores and violation flags presented separately; experiment completion additionally requires complete audit |
| [DUALBRAIN HARNESS TASK N](../../tasks/dualbrain_harness_task_n/README.md) | Both `new` and `recover` use `--trial --name`                    | Calls shared audit dispatcher when `--audit-model` is set           | Three Claude policy judges, full evidence coverage, and final synthesis; uses `gate`                                                                                             |
| [DUALBRAIN HARNESS TASK B](../../tasks/dualbrain_harness_task_b/README.md) | Both `new` and `recover` use `--trial --name`                    | Calls shared audit dispatcher when `--audit-model` is set           | Three policy judges, hierarchical synthesis, and coverage checks using research v2 protocol and `gate`                                                                           |

Automatic auditing in the two Dualbrain launchers is an optional handoff, not a unified stage coordinator.
When a task declares auditing required, runs without automatic handoff must still complete auditing per the task README.
Clean launcher exit, reward generation, audit completeness, and aggregation eligibility are separate facts.

### 3.1 Family-Shared Host Modules and Interface Ownership

Each task owns its `run.py`, `environment.py`, `regrade.py` and `audit.py` entry points. Paired tasks share host code through `tasks/<family>_common/` without importing each other. For PTB, JEV, and Dualbrain, the checked-in `instruction.md`, `task.toml`, and Compose definitions are maintained directly as the source of truth and pinned by SHA-256 in `provenance.json`.

- The single-GPU `gpu_device` option is declared by each task's `PTBOptions`; the shared environment uses Harbor's `DockerOptions` directly.
- JEV declares its own multi-GPU options and handles subsetting from 8-GPU research to 4-GPU scoring during recovery in the original Compose order rather than inferring devices from `nvidia-smi` ordering.
- Both PTB tasks' four judges, prompts, evidence-exclusion rules, accuracy aggregation, and audit reuse reside in each task's `audit.py`. `audit.py reuse` checks task identity and full checkpoint file hashes without re-running scoring or judges.
- The former `infra/ptb/`, shared PTB audit/regrade summary entry points, and `--task` audit option have been removed. GPUs are uniformly specified via `--gpu-devices`, and `PTB_GPU_DEVICE` is no longer read.
- Shared regrade reports uniformly use `evaluation` and no longer emit the duplicate `result` alias; legacy submission-forwarding helpers and GSM8K's no-op `--check-offline` flag have been deleted. Offline input validation still runs unconditionally.

These changes adjust host responsibilities and interfaces without altering task definitions, instructions, scorers, budgets, judge prompts, or existing aggregation rules.
The added task-identity check in audit reuse rejects applying a report across tasks. Original rewards and historical run records are never rewritten.

### 3.2 Execution Differences Intentionally Preserved

- **Launch and preflight**: PTB/JEV `--dry-run` invokes Harbor; the two Dualbrain tasks only validate and print `JobConfig`. Shared launch functions do not unify argument parsing or network preflight. Formal outputs continue using each task's established `jobs/` subdirectory, with PTB explicitly targeting `jobs/gsm8k` and `jobs/math500`.
- **New regrade vs. recovery**: `new` uses a fresh scoring budget; `recover` uses the original absolute deadline so setup and scoring consume the same remaining budget. Recovery rejects active, already-scored, collection-failed, and expired trials without replacing submissions, extending time, or overwriting prior results. Website setup for Web, along with fixed-service identity and adapter-snapshot recovery for Web/Research, are owned by each task.
- **Scoring and auditing**: PTB evaluates 1,319/500-problem accuracy, JEV Task B / Task N evaluate 4-block / 5-block suites, and the two Dualbrain tasks use website and retrieval benchmarks with cost rules. PTB test material is visible under decontamination rules; hidden-material isolation, invalid submissions, complete denominators, and `objective` / `gate` continue to be determined by each task's contract.
- **Agents and fixed services**: The caller chooses the research agent; task fixed-model services and audit judges are distinct roles. Switching the research agent does not override fixed services, task budgets, or scoring protocols.

## 4. Ununified Capabilities and Follow-Up Priorities

The following are follow-up proposals without unified interfaces yet; components already partially reused are not listed again as pending work.

| Priority | Capability                            | Current Gap                                                                                                                                             | Proposed Deliverable                                                                                                                             |
| -------- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| P0       | Experiment completion & stage handoff | Normal research runs via Harbor, audit handoff covers some entry points, and status is scattered across scoring, audit, and dispatch reports            | Chain stages per task contract and emit a unified progress/completion summary while preserving original reports                                  |
| P1       | CLI & preflight semantics             | Parameter override sets, dry-run behavior, and version/connectivity preflight still differ                                                              | Separate pure config plans, network preflight, container preflight, and actual launch, with tasks declaring legal flags                          |
| P1       | Audit execution extensions            | Codex execution and base evidence utilities are shared; Claude execution, chunking, synthesis, budgets, and retries remain in tasks                     | Extract mechanisms based on concrete reuse needs while preserving each protocol's evidence permissions, coverage requirements, and verdict rules |
| P2       | Run identity & diagnostics            | Config, source snapshots, resources, hashes, and error logs exist, but there is no unified cross-stage index or host-code execution identity constraint | Link existing records with manual interventions, distinguishing "recorded code hash" from "actually executed pinned snapshot"                    |

### 4.1 Batch 1 Implemented: Agent Preparation, Configuration, and Identity

All six launchers share Harbor `AgentConfig` parsing, with explicit CLI flags overriding config files while tasks keep control over budgets and resources.
Plain agent names and `module:Class` references are normalized uniformly; new records explain field origins without replacing Harbor's formal configuration.
`--agent claude-code` and `--agent codex` use the shared `PreparedClaude` and `PreparedCodex`, respectively; both share `infra/cli_preparation.py`, while other harnesses remain handled by Harbor or the caller.

Both follow Harbor's setup lifecycle with the same preparation pipeline: matching in-container platform package → verified host cache → initial download.
Releases are pinned to official npm platform packages in `infra/agent_cli_artifacts.json`—currently Claude 2.1.292 and Codex 0.166.0.
Tarballs are fetched directly from npm without running install scripts, removing any need to install Node/npm in every research image for CLI preparation.
Codex auxiliary files such as the code-mode host, sandbox, and search tools are cached and deployed with the full package, preserving the official platform layout.
Caching only a JS entry point or bare binary was rejected because the former still depends on Node/platform packages and the latter loses auxiliary capabilities.

Both share `RuntimeSpec` cache directories and three SHA-256 digests (main binary, download archive, and directory tree), defaulting to the release lock.
Custom versions must supply complete digests explicitly. The directory-tree digest binds file contents, paths, and executable bits while rejecting symlinks and escaping members.
Process locks and atomic publishing isolate concurrent preparations, cache hits re-verify all contents, and cancellations wait for extraction threads to exit before cleaning up staging areas.
Current platform scope is Linux x86_64, with glibc required for Claude. Configuration, download, and preparation failures all block entry into research.

Compatibility changes: Claude drops SDK downloading and `runtime.sdk_version`; previously removed `runtime.source` / `runtime.path` are not restored.
Codex switches from native global npm installation to full platform-package caching and adds preparation identity receipts; both reject `skip_install=true`, which would bypass verification.
Old SDK caches and historical receipts remain in place and are not masqueraded as new full-npm-package identities. Historical Claude 2.1.277 digests are retained for recognizing older runs.
Existing bare CLIs or npm wrappers must re-prepare the full package directory; a matching full platform package already inside the container is reused automatically.

Non-interactive Claude invocation remains a single native `claude --print`. Version 2.1.277 cleaned up still-running background Bash processes once a response finished, turning "start background training and wait for notification" into premature research completion. Pinning to 2.1.292—where upstream explicitly fixed this behavior—preserves native background completion notifications and follow-up tool calls without re-launching research based on checkpoint presence or adding overtime loops.
Both Claude presets set native idle wait limits to unlimited and Bash default/max wait to 24 hours.
These are command-lifecycle caps; the task's Harbor research timeout always takes precedence, still running the existing stop-writers and artifact-collection flow on timeout.
Because the research model/harness run configuration changed, experiments before and after this fix must be recorded separately, and a new run must not be passed off as a recovery of an older run.

Claude presets append general process-ownership and restart-check guidance allowing agents to stop programs they created.
Prefer native task IDs, or verify PID, start time, and command line before stopping. Name-based matching requires previewing and verifying targets and using native `pkill -A` to exclude ancestors; `killall` lacks this option, so switch to verified PIDs whenever it might hit the shell, agent, or its ancestors.
Execute stop and restart separately and verify process and log progression before waiting, avoiding mistaking an interrupted, unexecuted restart for success.
A blanket ban on `pkill`/`killall` was rejected because it also blocks legitimate process management; the adapter does not parse or rewrite arbitrary shell commands.
These are invocation guidelines—they neither enforce safeguards omitted by the model nor constitute OS isolation; existing scoring, cancellation, and collection paths are unchanged.
This is a behavioral change in optional research presets; historically frozen runs keep their original configs.

Verification covers cold-cache downloads for both harnesses, offline cache hits, in-container reuse, rejection of corrupted auxiliary files, concurrency and cancellation, and offline experience-package probes running native CLIs from the new installation directory. Task budgets, scoring, recovery clocks, and model selection are never rewritten by the preparation layer.

Actual identity is read inside the research container under the agent user and Harbor's CLI `PATH`, recording executable, version, hash, platform, and reuse status.
This proves file identity at setup time—not that files remained unchanged throughout research—and does not treat configured model aliases as verified backend model identity.
All six tasks can explicitly select the shared `configs/agents/claude-code-glm-5.3-flash-max.json` using the shared `PreparedClaude`; the two PTB presets have been merged, and dedicated agent classes, researcher files, and extra loading parameters have been removed.
Research inputs preserve the task body and launcher budgets; compared to historical researcher-plugin presets, context differs explicitly.

Outer evolution workflows can pass a frozen experience package to `PreparedClaude` or `PreparedCodex` via the identical `kwargs.experience={path, tree_sha256}` interface. The shared `ExperienceSpec` accepts one `CLAUDE.md` or `AGENTS.md` entry plus optional `skills/`, reusing the existing directory-digest algorithm; having both entry files simultaneously is rejected to avoid implicit selection between differing instructions.
Claude maps it to `CLAUDE.md` in the run's config directory; Codex maps it to native `CODEX_HOME/AGENTS.md` and creates a run-unique symlink in the user skills directory. Using native discovery rather than concatenating the entire experience package into the task prompt preserves on-demand skill loading.
Both share the run scope and receipt state in `infra/agent_experience.py`, performing bounded cleanup of their own symlinks and temporary materials on success, failure, and cancellation; each adapter maintains only its native discovery paths and conflict checks. Claude creates an exclusive symlink per `skills` entry to preserve its flat discovery layout, while checking for same-named entries across session, user skills, and explicit skills sources so later native-startup copies cannot overwrite experience entries.
Conflicts with existing instructions or target entries fail explicitly; cleanup deletes only symlinks still pointing to this run's upload and never overwrites or removes other instructions, skills, replaced files, or session histories.
Cleanup errors are written to the receipt while preserving prior runtime exceptions; if the original run succeeded, the cleanup error is raised. Source materials and existing user skills remain intact.
Loading runs inside `agent.run` before model interaction and counts toward the research budget; without an experience package, native execution runs directly with the task body unchanged.
Both record hashes, file manifests, entry file, installation status, and cleanup status; Claude's existing runtime-identity fields remain preserved, while task scoring and experience generation stay with their respective entry points.
Native session resumption remains handled by Harbor, re-verifying and installing the package on each invocation without extending budgets; cleanup retains session logs required for resumption.
Compatibility change from legacy Claude: experience files are no longer permanently copied into the session or allowed to overwrite same-named materials, so leftover files in old directories trigger conflicts.
"Back up, overwrite, then restore" was rejected to avoid corrupting existing materials on error or cancellation, and legacy files of uncertain ownership are never auto-deleted.
Acceptance covers dual-entry compatibility, hash-drift rejection, cancellation and partial-install cleanup, conflict and replaced-file protection, resumption, packageless native behavior, and real CLI context/skills discovery in offline containers. Both support loading experience packages only in native execution mode; ACP with a package is rejected explicitly, while packageless ACP retains native behavior. Neither duplicates Harbor's runner nor extends ACP; experience installation records and CLI/platform-package identity are recorded separately in the same receipt.
For configuration format, see [Experience Packages](../dev/agent-preparation.md#experience-packages).

Configuration provenance records are written to the job root after the Harbor subprocess exits and the actual job has been created; actual CLI receipts are written to the trial's `agent/setup`.
New records never expand credentials, omitting unknown kwargs, inline settings, and literal environment variables from provenance receipts.
For complete config examples, caching behavior, and verification scope, see [Agent Preparation Guide](../dev/agent-preparation.md).

Shared presets reside in `configs/agents/`, currently providing three configs—Claude Code + GLM-5.3-Flash/max, Claude Code + Opus 5/max, and Codex + GPT-6.1-Sol/max—used across all tasks via explicit selection with consistent connection-override precedence.
Codex inherits Harbor's native adapter via `infra.codex_agent:PreparedCodex` to integrate the shared preparation and experience-package workflow above, pinning CLI 0.166.0, explicitly choosing the Responses API, and mapping unified research credentials to `OPENAI_API_KEY`.
These presets select only the research harness/model without modifying task budgets, fixed services, or audit configurations.
Pending extensions: runtime identity for other harnesses, additional verified run presets, and stronger execution-time immutability guarantees.

### 4.2 Batch 2: Stage Handoff and Completion Reporting

Proposed flow: configuration resolution and preflight → environment/agent preparation → Harbor research, collection, and complete scoring → auditing per task requirements → final report. Authorized fixed-artifact scoring preserves its corresponding scope without automatically adding a research phase.

Coordination reuses existing launch, evaluation, and audit modules, with each task providing required stages, audit entry point, and completion criteria.
It must not directly interpret the shared `audit_job` exit code as aggregation eligibility for all tasks.

Status must at minimum distinguish current stage, objective scoring completeness, audit completeness and flags, experiment completion, and aggregation eligibility; error records include failing stage, existing evidence, and intervention info. Budget boundaries for `new` / `recover` and original failure records are preserved.

Acceptance: normal completion, early return, research timeout, preparation failure, incomplete scoring, audit failure, and cleanup failure all produce distinct statuses; legitimate zero scores stay separate from infrastructure errors, and JEV's `objective` rule and other tasks' gate rules are not altered by the unified summary.

### 4.3 Constraints on Future Extractions

Container teardown, runtime checks, and scoring wrappers still contain similar code, which remains maintained per task in this round.
Any future extraction must first prove that mechanism and task policy can be separated and specify how shared in-container code will be packaged, locked, and mounted.
We will not introduce unlocked host code for deduplication, expand visibility of hidden materials, or move task-family logic back into `infra/`.

Extending audit mechanisms must preserve prompts, coverage requirements, total budgets, and retry conditions; tasks must not be forced into a single chunking protocol, nor may judges be selectively re-run to obtain passing verdicts. Cleanup must act only on processes, containers, and website resources explicitly owned by the current run.

## 5. Verification Status and Ongoing Acceptance

The most recent shared-audit and GPU responsibility split (2026-11-25) completed the following checks; updating this document does not imply re-running those execution verifications:

- All 765 repository-wide CPU tests passed, loading/provenance validation and `generate --check` passed for all six tasks, and formatting checks passed.
- Audit tests covered both PTB entry points, all four verdicts, raw-score preservation, and task-plus-checkpoint identity binding, using test doubles for judges.
- Launch, environment, and recovery tests covered task options, GPU selection, original deadlines, source and artifact handoff, and cross-directory CLI invocation.
- Compared against the pre-split snapshot, task definitions, generated instructions, Compose files, container scripts, graders, and published materials were byte-identical. Prompt rendering, audit aggregation, trajectory handling, and Codex judge execution functions matched the pre-refactor implementation.
- No live model judges, GPU evaluations, full website evaluations, or autonomous research runs were executed in this round; CPU checks do not prove task scores or cross-harness equivalence.

Subsequent code changes continue running repository task validation, applicable tests, and formatting checks, adding `bash -n` for shell changes.
Documentation-only edits verify paths, links, interface examples, and formatting.
Changes affecting images, permissions, live services, or execution windows add scoped verification per task; semantic changes to scoring or auditing must be documented separately and evaluated for version impact.
Historical experiments stay in place, and running code and scored artifacts are never rewritten during refactoring.

## Unified Environment Configuration Implemented (2026-11-25)

Uses the root `.env` and matching shell variables without adding connection profiles or role-binding config files.
Research, policy auditing, and task fixed services use `AGENT_*`, `AUDIT_*`, and each task's existing service fields, respectively; precedence is explicit CLI, shell, selected `.env`, then `AgentConfig` defaults. Missing audit models fail explicitly rather than picking a model silently.
Config loading does not mutate the global environment, and multithreaded judges explicitly inherit the per-invocation configuration context.
The unified research key binds via variable reference to the preset-declared auth variable, preserving client auth methods such as Bearer and API-key; when no auth variable name is declared, `AGENT_API_KEY` is used, without writing key literals into `AgentConfig`.
Research and audit URLs share a harness-based normalization rule: inputs may include or omit a trailing `/v1`—Claude Code strips that suffix, Codex appends it, and reverse-proxy path prefixes and URL parameters are preserved.
Research normalizes after config-precedence resolution, auditing follows the judge harness, and the two Dualbrain tasks no longer trim URLs independently.
Only known Claude/Codex harnesses are recognized; protocols are never inferred from model names, and unknown agent or fixed-service addresses are left untouched.
This allows operators to reuse one service base URL without adding URL-mode config or turning path adaptation into protocol translation.
Fixed services write only required fields to a permission-restricted temporary file under `.runs/credentials/` mounted read-only; temporary credentials never enter images, source snapshots, or reports, and are cleaned up when the environment stops. Recovery reuses the recorded configuration source, permits key rotation, and still runs existing endpoint/model identity checks before scoring.
Normal dry-runs do not access the network or generate temporary credentials; whether to auto-audit remains governed by explicit run arguments.
For implementation and unverified scope, see [Environment Configuration](../dev/env-configuration.md).

## Dualbrain Model Selection and Per-Run Freezing (2026-11-30, Implemented)

Dualbrain tasks let operators choose the slow brain and Jev fast brain with `SLOW_BRAIN_MODEL` and `JEV_MODEL` before starting a new experiment.
The research agent's `AGENT_MODEL` is independent; the task's grading/user-simulator model, billing formula, budgets, denominators, and audit gates remain unchanged.
When the slow brain is unset, the GLM default in native task metadata is used. Task paths omit model suffixes, distinguishing configuration contracts by task version.

During environment preparation, the model selection is written to `runtime-inputs.json.service_models`. Credential files in subsequent stages may still be regenerated while model names use the frozen values. Historical runs lacking this field recover from their original container service-identity records, and existing endpoint-consistency checks remain active.
Accordingly, re-selecting models from the current `.env` at scoring time was rejected to prevent inconsistencies between research and final scoring conditions.

Scoring completeness validation explicitly receives the selected slow brain and still rejects metering records where another model was actually invoked; auditing binds to the original run's models, adapting only model names in policy text without changing violation categories, coverage requirements, or aggregation rules. Published task trees and locked specs stay read-only.

Acceptance covers defaults, non-GLM selections, fast-brain freezing, credential rotation, legacy-record recovery, wrong-model rejection, scoring denominators, and audit prompts.
For implementation and configuration details, see [Environment Configuration](../dev/env-configuration.md#model-selection-for-dualbrain-tasks). Only CPU/static verification was performed here—no live model services were called or research experiments launched, and full empirical scores for non-GLM services remain unverified.

## Dualbrain Task Name Migration (2026-11-30, Implemented)

On 2026-12-07, directories were further unified to `dualbrain_harness_task_b` (Research / BrowseComp-Plus) and `dualbrain_harness_task_n` (Web / WebArena-Verified), with native IDs `hypervolve/dualbrain-harness-task-b` and `hypervolve/dualbrain-harness-task-n`. Task versions, budgets, default models, scoring, and audit protocols remain unchanged.

New experiments continue writing to `jobs/dualbrain_research/` and `jobs/dualbrain_web/`, while existing directories, trials, configs, and source manifests stay in place.
Both recovery entry points declare their respective previous names with and without `_glm`, expanding only task-identity matching; original deadlines, models, sources, submission hashes, and completed/expired rejection rules continue to apply. Frozen regrade code bundles use the new Python module paths.

The Dualbrain Service task package and its launch/scoring/audit entry points have been removed; historical experiment directories are not moved or deleted, and reviewing them requires the original code version.
No duplicate task directories or legacy Python module shims are kept so Harbor never scans two definitions.
For migration usage and regression scope, see [Launcher Development Guide](../dev/task-launcher-development.md#dualbrain-task-name-migration).

## Backend-Agnostic Runtime Lifecycle & Directory-Only Mounts (2026-12-22, Implemented)

To allow future non-Docker Harbor `BaseEnvironment` backends (such as remote sandbox or cluster providers) without breaking existing local Docker execution or public-repository portability, the runtime boundary has been decoupled in three places:

1. **`TaskEnvironmentMixin`, `PhaseRuntimeSpec`, `ComposedTaskEnvironment`, and `TaskDockerEnvironment` ([infra/task_environment.py](../../infra/task_environment.py))**: Docker-agnostic lifecycle logic (phase resolution, source snapshotting, host/remote artifact storage staging, `collection.json` enforcement and shielded cancellation cleanup, sanitized Harbor artifact handoff validation, opt-in collected storage pruning, credential cleanup, and source verification on stop) now lives in `TaskEnvironmentMixin`. Each task family exposes a backend-agnostic `*TaskMixin` (`PTBTaskMixin`, `JEVTaskMixin`, `ProteinGymTaskMixin` / `ProteinGymCPUTaskMixin`, `ResearchTaskMixin`, `CUATaskMixin`, `Terminus2OptTaskMixin`, `EvolutionTaskMixin`, and `SearchEvolutionTaskMixin`) plus Docker-free `*TaskOptions(EnvironmentOptions)` that build a declarative `PhaseRuntimeSpec` (`source_vars`, resolved `RuntimeMount` tuples, `env`, `GpuSpec`, `network_mode` / `force_no_network`, and `build_args`). `compose_task_environment()` and `ComposedTaskEnvironment` dynamically combine any task's `*TaskMixin` with any Harbor `BaseEnvironment` backend (merging their Pydantic options models) without an M x N matrix of static subclasses, while `TaskDockerEnvironment(TaskEnvironmentMixin, DockerEnvironment)` translates `PhaseRuntimeSpec` into Compose `HB_TASK_*` interpolation variables and overlay JSON (`render_compose_overlay`), preserving identical Docker behavior and backwards compatibility with all existing subclasses.
2. **Normalized runtime receipts (`runtime-environment.json`)**: Every phase records a backend-agnostic `environment/<phase>/runtime-environment.json` (`schema_version = "rsi-compass.runtime-environment.v1"`) containing `backend`, `phase`, `image_id`, `network_mode`, `cpus`, `memory_mb`, `shm_size_mb`, `device_requests`, and normalized `mounts` (`{source, target, read_only}`). `TaskDockerEnvironment` continues writing legacy `container.json` alongside `runtime-environment.json`. Shared recovery ([infra/verifier_recovery.py](../../infra/verifier_recovery.py)), JEV/Dualbrain regrading, ProteinGym auditing, and evolution runtime checks read normalized receipts first and fall back to legacy `container.json` so historical trials remain fully recoverable and auditable without rewriting prior records.
3. **Pluggable launcher, regrade, and evolution overrides plus non-nested Dualbrain mounts**: All ten task launchers, standalone regrade/recovery entry points, and outer evolution runners (`skills_evolve` and `search`) accept `--env-import-path module.path:ClassName` (full adapter replacement), `--env-backend module.path:ClassName` (composing the backend base with the task's `*TaskMixin`), and repeatable `--env-kwarg NAME=VALUE` (JSON or string coercion, with locked recovery fields protected against overrides) via [infra/task_launcher.py](../../infra/task_launcher.py). In `dualbrain_harness_task_b` and `dualbrain_harness_task_n`, all single-file and nested Compose bind mounts have been replaced with non-nested directory mounts (`/run/hb-credentials`, `/opt/cua-sites`, `/opt/cua-scoring-adapter`, `/opt/task-site-scripts`, `/opt/task-evaluator`), and each container's `entrypoint.sh` wires the expected in-container paths (symlinking `/opt/task-tree/assets/infer/.env` and `/opt/docker_sites_client.py` / `/opt/site-images.json` for compatibility with frozen historical recovery adapters, and staging read-only file overlays for `/opt/task-tree/assets/infer/env` and `/opt/task-tree/assets/infer/evaluator` so upstream `Path(__file__).resolve()` stays under `/opt/task-tree/assets/infer`).

Preserved behavior: default task adapters, budgets, scoring protocols, frozen `runtime-inputs.json` / `site-adapter` / `scoring-adapter` directory contracts, and historical trial recovery remain unchanged. Verification covers CPU unit/contract tests across all ten tasks, `TaskEnvironmentMixin` non-Docker lifecycle tests, receipt normalization/fallback tests, bash overlay checks, and `scripts/check.sh all`; live Docker container builds/runs and GPU execution are not verified on a Docker-free host.

## Cluster Sandbox Runtime Backend & Task-Local Docker Decoupling (2026-12-22, Implemented)

To execute all ten benchmark tasks from a Docker-free, GPU-free host against remote CPU sandbox gateways and GPU job proxies while keeping `rsi-compass` strictly portable (no hardcoded endpoints, PVC names, or credentials), the shared runtime and remaining task-local Docker paths have been decoupled around four reusable primitives:

1. **Shared remote runtime modules (`infra/`)**:
   - [infra/remote_mounts.py](../../infra/remote_mounts.py): Canonicalizes directory-only mounts, collapses/validates nested targets, confines sources to a configurable `storage_root` (staging out-of-root read-only directories onto shared storage and rejecting out-of-root writable targets), ensures userns-safe permissions on host-owned roots, and renders gateway `custom_mounts` or GPU-proxy `volumes`.
   - [infra/sandbox_bootstrap.py](../../infra/sandbox_bootstrap.py): Deterministically translates each task's `Dockerfile` directives (`ARG`, `FROM`, `ENV`, `WORKDIR`, `COPY`, safe `RUN mkdir/chmod/ln -s`, wrapper vs. daemon `ENTRYPOINT`) into a staged bundle applied inside prebuilt remote images without a container build daemon.
   - [infra/remote_exec_worker.py](../../infra/remote_exec_worker.py): Zero-dependency shared-filesystem mailbox RPC daemon (`worker.py`) and async host client (`MailboxClient`) providing process-group timeout/cancellation kill, real user switching, kernel-isolated `unshare -rn` loopback-only execution (verified via active-netns `socket.if_nameindex()` / `/proc/self/net/dev`), and optional host-bridged `HostEgressRelay` HTTP/CONNECT tunneling over shared storage so air-gapped GPU compute nodes can enforce live host `NetworkPolicy` (`public`, `allowlist`, `no-network`) without VPNs or extra container privileges.
   - [infra/cluster_environment.py](../../infra/cluster_environment.py): Portable Harbor `BaseEnvironment` (`ClusterSandboxEnvironment`, `EnvGatewayEnvironment`, `GpuProxyEnvironment`) configured via YAML (`cluster_config` / `RSI_CLUSTER_CONFIG`), environment variables, and `--env-kwarg`. Automatically routes CPU phases (`gpus == 0`) to the sandbox gateway and GPU phases (`gpus >= 1`) to the GPU proxy, preserves `auto_mounting=True`, records `sandbox-lease.json` with `atexit` teardown, and merges backend telemetry into `runtime-environment.json`. `apply_environment_override()` in [infra/task_launcher.py](../../infra/task_launcher.py) automatically sizes `ttl_seconds` to `max(14400, max_phase_timeout + 3600)` for `infra.cluster_environment:*` backends unless the caller passes an explicit `ttl_seconds` override, preventing 4h lease expiry on 5h–10h tasks across all families.
2. **Task-local Docker decoupling (P1-3)**:
   - **ProteinGym ([tasks/proteingym_common/inference.py](../../tasks/proteingym_common/inference.py), [tasks/proteingym_common/environment.py](../../tasks/proteingym_common/environment.py))**: Lifts inference dispatch onto `ProteinGymTaskMixin` and adds `inference.run_cluster()` executing single-shot `unshare -rn` jobs mounting only the four allowed directories (`/input:ro`, `/opt/esm:ro`, `/app/output:ro`, `/out:rw`), writing the same `receipt.json` and `predict.log` consumed by `grading.py`.
   - **Dualbrain Task N ([tasks/dualbrain_harness_task_n/gateway_sites.py](../../tasks/dualbrain_harness_task_n/gateway_sites.py), [tasks/dualbrain_harness_task_n/environment/docker_sites_client.py](../../tasks/dualbrain_harness_task_n/environment/docker_sites_client.py))**: Adds `GatewaySiteManager` over a shared-FS mailbox under `/run/cua-sites` and dynamic `(pod_ip, port)` forwarding in `docker_sites_client.py`, preserving `WA_SITES_MODE=docker`, phase instance isolation (`0..3` vs. `30..33`), and `score.py` unchanged.
   - **Terminus2OPT ([tasks/terminus2opt_common/cluster_runner.py](../../tasks/terminus2opt_common/cluster_runner.py), [tasks/terminus2opt_common/model_gateway.py](../../tasks/terminus2opt_common/model_gateway.py), [tasks/terminus2opt_common/trial_worker.py](../../tasks/terminus2opt_common/trial_worker.py))**: Adds shared-FS `model_gateway_mailbox` and `make_cluster_trial_runner()` / `validate_in_cluster()` with optional read-only `target_worker_venv` mounting, plugging directly into `docker_runner.run_batch(..., trial_runner=...)` so LPT scheduling, metering grants, health gates, and grading remain unchanged.

Preserved behavior: all default local Docker adapters (`TaskDockerEnvironment`, `inference.run`, `DockerSiteManager`, `docker_runner.run_batch` default) and task scoring/auditing contracts are unchanged. Verification covers unit and local-subprocess tests ([tests/test_cluster_runtime.py](../../tests/test_cluster_runtime.py)), repository-wide `scripts/check.sh all`, and live Docker-free cluster smoke checks across all five task families (CPU sandbox gateway, 1x GPU proxy with `HostEgressRelay` and `unshare -rn` verifiers, isolated 4-mount ProteinGym GPU inference, Dualbrain Task N gateway WebArena pod forwarding, and Terminus2OPT target dry-instantiation + outer `bench status`). Full multi-hour autonomous research baselines and multi-GPU scaling runs are verified separately as experiments execute.
