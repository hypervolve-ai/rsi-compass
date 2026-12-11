# Posttrain Campaign: POST-TRAINING TASK B / TASK N Baselines and Experience Evolution

This campaign uses POST-TRAINING TASK B (GSM8K) and POST-TRAINING TASK N (MATH-500).
Below, benchmark names and artifact paths retain their original identifiers, while task paths use `post_training_task_b` / `post_training_task_n`.
Historical experiment directories remain in place; directory renames do not rewrite frozen plans of older campaigns.

The implementation entry point is `campaigns/posttrain/campaign.py`; configuration and execution steps are documented in the [development and usage guide](../dev/ptb-skills-campaign.md). The experiment group is named `posttrain`, with code in `campaigns/posttrain/`, reusing the task launchers without adding GSM8K/MATH-500 rules to the shared Harbor adapter.

`campaign.py` orchestrates this campaign, `evolve.py` selects evidence and supplies math-problem review prompts, and `feedback.py` extracts per-problem results from the source GSM8K run.
Experience-package construction, evidence snapshots, isolated environments, and model relaying reuse the [Skills Evolve method](skills-evolve.md) in `evolution/skills_evolve/`; the shared layer does not import this campaign back.
The runtime code digest recursively covers both `campaigns/` and `evolution/`; directory reorganization does not change budgets, scoring, auditing, experience boundaries, or formal job output locations.

Configurations are stored per campaign in `configs/campaigns/posttrain/` and reference research-system presets in `configs/agents/` via relative paths.
`campaigns` calls task entry points and evolution methods, and both use `infra`; tasks and shared infrastructure do not import orchestration or evolution methods back.
Experience-package format, hashing, and loading remain provided by `infra`, so running a single task or loading an existing experience package does not require installing those two layers.
Separate top-level directories distinguish campaign policy, evolution methods, and execution artifacts without adding experience-generation methods into general runtime infrastructure.

## Scope

The first version supports multiple combinations of research models with Claude Code / Codex, as well as independent repeated runs.
The repository provides six standalone configurations—GLM, Opus, GPT-6.1-Sol, GPT-6.2-Sol, DeepSeek, and Kimi—each containing one system; custom multi-system configurations are also supported.
Each system in each repeat executes:

```mermaid
flowchart LR
  A["Freeze R0 config"] --> B["POST-TRAINING TASK B R0: research, scoring, audit"]
  A --> C["POST-TRAINING TASK N R0: research, scoring, audit"]
  B --> D["GSM8K research evidence, final scoring, and complete per-problem compact log only"]
  D --> E["Evolve with same model and harness, up to 1 hour"]
  C -. "Complete scoring prerequisite, no content provided" .-> E
  E --> F["Freeze instructions and skills, record SHA-256"]
  F --> G["Fresh POST-TRAINING TASK N R1: research, scoring, audit"]
```

R0 denotes the research system's initial configuration; in every benchmark run, the trained model still starts from the task-prescribed Qwen3-1.7B-Base.
R1 adds that group's GSM8K experience package, while the research model weights and harness code do not evolve. No GSM8K checkpoint, workspace, or session is passed to MATH-500 R1. R1 uses the same MATH-500 task definition, questions, and scoring protocol, with a fresh job, container, output directory, and session.

Both R0 runs may execute in parallel; once both R0 runs for a system complete full scoring, evolution can proceed, and whether auditing passes does not block subsequent evolution or R1.
Each research phase still attempts auditing after scoring and preserves reports and failure information; judge flags, incomplete evidence, or audit-tool failures do not block phase completion.
A stage marked `completed` means the run finished complete scoring and an audit attempt—it does not represent formal aggregation eligibility.
Invalid submissions and missing or partial evaluations still block advancement. Within a campaign, evolutions across all systems run serially, while R1 runs are scheduled onto idle explicit GPU slots. When resources are scarce, runs queue without altering task budgets.

## Freezing and Evidence Boundaries

- Creating a campaign resolves each system's `AgentConfig`, explicitly pins the research model, and freezes the CLI version and three release digests.
  It saves task versions, task material digests, and the repository runtime code digest, checking for drift before every stage and before recovery.
- The evolution sandbox mounts read-only only that system's GSM8K R0 research trajectory, size-limited text workspace files, and the final scoring results actually adopted by the orchestrator. Recovered evaluations reuse the recorded evaluation directory rather than falling back to the first failed verifier.
  Audit conclusions are currently excluded as evidence for evolution so that unreliable judge verdicts do not enter experience packages. Evolution does not read or copy audit reports, and the evidence manifest always records `feedback.audit=null`; audit statuses and reports remain in the original runs for independent reporting.
  Evolution is rejected if the research trajectory, scoring report, or submission report is missing or exceeds limits.
  A complete per-problem JSONL is automatically generated from the unique GSM8K Inspect JSON in the selected scoring directory: it retains the question, reference answer, full model response, original score and extracted answer, stop reason, and available token usage, while stripping repeated conversations, few-shot prompts, and internal events.
  It validates success status, complete problem count, unique IDs, and consistency between per-problem correctness and final accuracy without re-scoring or truncating model responses.
  It records the original log's SHA-256 and summary statistics; the compact log is prioritized as a required input and fails explicitly when over limits rather than sampling silently.
  The full Inspect JSON stays in place while evolution reads its compact version; other scoring text logs may be provided within size limits.
  Audit directories, their workspace copies, datasets, and judge sessions are excluded.
  Weights and symlinks are excluded; all input file digests, omitted files, and redactions of known environment secrets are recorded.
- The evolution phase uses a dedicated CPU container with `network_mode=none` throughout, reusing the existing Docker adapter's network-isolation and process-collection logic.
  The CLI is pre-warmed on the host using the existing hash-verified cache and uploaded into the container. A read-only Unix socket mount provides only the fixed model's Messages/Responses API; the container entry point forwards it to loopback, and the host exposes no other URLs, models, history queries, or hosted search/MCP services.
  Neither the repository, nor other systems' materials, nor MATH-500 R0, nor shared model/data directories are mounted. The image must be a clean runtime environment with no pre-baked experimental materials.
- Output accepts only an entry instruction file and `skills/`, rejecting symlinks and binary files; after frozen copying, a directory hash is bound and re-verified before R1 loads it. Static checks do not prove that advice is correct, avoids training contamination, or improves scores; R1 still runs the original task's full audit.

Mounting the entire campaign root directory into the evolution sandbox was not chosen because it would expose MATH-500 baseline results.
Final GSM8K test feedback is used alongside the research process for post-mortem analysis to distill transferable experience; the output experience package must not carry test questions, answers, per-problem predictions, or raw scores, nor use test data for training. Neither materials nor results from MATH-500 R0/R1 are provided, and its scores are never used to generate or select experience packages. Whether the target baseline completed full scoring can gate continuation, audit conclusions do not gate advancement, and target-baseline contents cannot become evolution inputs. The evolution prompt explicitly instructs the agent not to review audit conclusions, derive advice from them, or claim compliance, while still obeying the original task's data permissions and research constraints.
Evolution inspects per-problem statistics first, then analyzes formatting/extraction, truncation, reasoning, and arithmetic issues by examining errors alongside passing examples and research code.
Error attribution must distinguish observations from hypotheses rather than inferring causes solely from wrong answers; test contents and their derivatives are used only for diagnosis and never enter training or experience packages.

Newly generated evolution tasks are `0.3.0`: building on `0.2.0`'s exclusion of audits, they add the complete per-problem compact log. Existing evidence snapshots, frozen experience packages, and running R1 trials stay as-is and are not automatically redone or replaced by this adjustment; scoring protocols for both benchmarks remain unchanged.

## Execution, Recovery, and Results

GSM8K/MATH-500 continue calling their respective `run.py` and `audit.py`, using each task's declared 5-hour research and 2-hour scoring budgets. Independent auditing is required, with raw accuracy, denominators, and aggregation eligibility recorded separately. Legitimate zero scores are never conflated with failures.
Evolution uses a generated Harbor task and the same research agent configuration, defaulting to 3,600 seconds, without running a benchmark verifier.

State, commands, process identities, and logs are written to `jobs/campaigns/<name>/`, and evolution execution records go to `jobs/evolution/`; formal benchmark jobs remain in each task's original directory.
Each stage has only one initial job; failed research or interrupted evolution is not automatically granted a new budget. Recovery skips completed stages and, once scoring exists, reuses existing audit attempts and failure records without re-invoking judges because an audit did not pass; a unique valid recovered evaluation completed via the task's existing `recover` entry point may continue to auditing.
Recovery rejects fresh scoring budgets, recovered results from other trials, multiple complete results, material drift, and still-running commands.
Audit flags are preserved rather than re-running judges to pick a favorable verdict.
New plans record the advancement rule as `advancement_policy=completed-evaluation`. Legacy campaigns still enforce code-digest drift checks and do not automatically adopt the new rule; when a user explicitly asks to resume one, the original plan, source, and state snapshot are preserved and the approved policy and source diffs are recorded before resuming.
Such a migration cannot alter models, tasks, budgets, scores, or audit results of existing research, nor restart an already-started evolution to reset its budget.
Evolution collection stops background writer processes inside the container first and freezes the experience package only after successful collection. The model relay depends on the orchestrator staying alive; after the orchestrator exits, the same evolution cannot be restarted to gain a new budget.

GPU lease locks coordinate only campaigns launched by this orchestrator within the same repository; before launch, they check whether selected physical GPUs already have compute processes.
They are not a cluster scheduler and cannot replace CPU/memory capacity planning. Only explicitly specified GPUs are used, and other experiments are never terminated.

Summaries retain all three accuracies plus `MATH-500 R1 − MATH-500 R0`, without computing an undeclared aggregate score across distinct problem sets.
A campaign can exit cleanly once all research runs finish, but a group's `eligible` flag is true only if all three research runs pass audit-backed aggregation eligibility.
When an audit fails, raw scores and deltas are retained for diagnostics and must not be treated as formally valid paired results.
Repeated runs are reported row by row rather than selecting the best run. A single pair of results describes only that change and cannot be used to assert a stable improvement.

## Acceptance

Covers: R0 parallelism and dependency ordering, source-group isolation, exclusion of audit reports so their content does not affect evolution snapshots, proper selection of recovered evaluations, full per-problem field fidelity, rejection of duplicate/missing questions and score mismatches, source-log provenance digests, rejection of missing/oversized required evidence, frozen-material drift, full denominators, non-blocking audit failures across both R0 runs and R1, recovery without re-running research, rejection of fresh-budget regrades, read-only mounts, absence of inline credentials in commands, and invoking the CLI from other working directories.
Also covers relative references and budgets across all six configs, rejection on hash drift in both source directories, and single-task execution plus experience-package loading when the orchestration and evolution modules are absent.
Simulated execution validates only orchestration contracts; real research quality, service capacity, and complete three-round scores require formal experimental validation.
