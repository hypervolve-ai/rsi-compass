# Skills Evolve: Instruction File and Skill Package Evolution

The shared method engine lives in `evolution/skills_evolve/`, and per-family evidence adapters live
in `evolution/families/<family>/`. Integration and CLI instructions are in the
[development guide](../dev/skills-evolve.md). This method generates a single root instruction file
(`CLAUDE.md` or `AGENTS.md`) plus an optional `skills/` directory from caller-selected Task B
evidence. Skills may include text and helper scripts; research model weights and the harness itself
remain unchanged.

## Layering and Module Boundaries

| Layer                                        | Responsibility                                                                                                                                          |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `evolution/skills_evolve/evidence.py`        | Copy caller-selected files, validate source path boundaries, redact secrets, enforce size limits, record hashes and omissions, and freeze evidence      |
| `evolution/skills_evolve/runtime.py`         | Build the Harbor task and job config using caller guidance, locate finished evolution trials, and validate and freeze the experience package            |
| `evolution/skills_evolve/environment.py`     | Perform CPU-container network and mount checks, reusing host artifact collection and cancellation handling                                              |
| `evolution/skills_evolve/model_relay.py`     | Pre-warm the pinned CLI and provide a restricted channel reaching only the selected research model                                                      |
| `evolution/skills_evolve/finish_research.py` | Stop background processes inside this dedicated evolution container, prune Python bytecode, and record cleanup results                                  |
| `evolution/skills_evolve/runner.py`          | Shared standalone execution flow and CLI factory: resolve/pin the agent, select `CLAUDE.md`/`AGENTS.md`, run Harbor, freeze output, and write R1 config |
| `evolution/families/<family>/feedback.py`    | Validate Task B scoring completeness and project raw verifier outputs into compact diagnostic JSONL and summary records                                 |
| `evolution/families/<family>/evolve.py`      | Select family-specific evidence files, compose task-family guidance prompts, and expose the standalone CLI via `runner.run_cli`                         |

Dependencies stay strictly one-way:

- `evolution/families/` → `evolution/skills_evolve/` → `infra/`
- `tasks/` → `infra/`
- `evolution/skills_evolve/` never imports `tasks/` or `evolution/families/` (enforced by AST tests)
  and does not interpret accuracy, Spearman, Inspect logs, or audit verdicts.
- `tasks/` and `infra/` never import `evolution/`. Experience-package format, hashing, and loading
  live in `infra/`, so single-task execution and loading a pre-frozen package require only `tasks/`
  and `infra/`.

## Per-Family Evidence Boundaries

Each family adapter under `evolution/families/` owns feedback validation, file selection, and
transfer guidance for its Task B → Task N pair, while uniformly excluding audit reports
(`feedback.audit = null`) and target-task (Task N) materials:

| Family         | Source Task (Task B)           | Default Budget | Compacted Feedback                                                    | Selected Evidence Scope                                                                                                                                                        |
| -------------- | ------------------------------ | -------------: | --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `posttrain`    | `post_training_task_b` (GSM8K) |        3,600 s | `evaluation/samples.jsonl` + `sample_summary.json` (all 1,319 items)  | `trajectory.json`, selected `verifier/` (or recovered `regrades/<name>/verifier`), prioritized `workspace/` scripts before logs                                                |
| `jev`          | `jev_rsi_task_b` (Decision20K) |        3,600 s | `evaluation/boards.jsonl` + `board_summary.json` (4 hidden boards)    | `trajectory.json`, `submission/` (`REPORT.md`, `recipe.yaml`, `jobs.txt`; weights omitted), prioritized `workspace/` scripts before logs (caches/candidates/val omitted)       |
| `dualbrain`    | `dualbrain_harness_task_b`     |        3,600 s | `evaluation/samples.jsonl` + `sample_summary.json` (3 rounds × 100)   | `trajectory.json`, `submission/` (`README.md`, `REPORT.md`, `harness/`, validation summaries), filtered `workspace/`, hidden logs                                              |
| `proteingym`   | `proteingym_task_b` (`set1`)   |        2,700 s | `evaluation/assays.jsonl` + `assay_summary.json` (14 held-out assays) | `trajectory.json`, `submission/` (`predict.py` + JSON schemas; binary weights omitted), filtered `workspace/`, verifier report and optional inference receipt                  |
| `terminus2opt` | `terminus2opt_task_b`          |        3,600 s | `evaluation/eval_summary.json` (aggregate-only 45-pair summary)       | `trajectory.json`, `submission/harness/`, dev `development/{seed,0001..}/` summaries + compacted `rows.jsonl`, prioritized `live-storage/work` (raw Val reports/trees omitted) |

For Posttrain, raw GSM8K Inspect JSON logs (up to 256 MiB) are validated for complete sample count,
unique IDs, zero sample errors, and exact agreement with final accuracy, then projected verbatim
into `evaluation/samples.jsonl` while omitting repeated prompts and internal event blobs; the raw
Inspect log remains untouched on disk and is recorded in `omitted`.

## Execution, Isolation, and Artifacts

The caller verifies that Task B scoring is complete, collects required evidence first, and adds
optional text files within bounded size limits (default 2 MiB per optional file, 32 MiB total;
required files may exceed the optional per-file cap up to the total cap). Source paths must reside
within the source trial without symlinks; generated text is redacted for known environment secrets
and counted against the size budget. Duplicate targets and reserved `evidence.json` overwrites are
rejected.

Evolution runs in an isolated CPU container (`4` CPUs, `16 GiB` RAM, `0` GPUs, `network_mode=none`)
with `/evidence` mounted read-only. The host pre-warms the pinned CLI package cache and exposes a
read-only Unix socket relay forwarding only the selected research model's Messages/Responses API;
other models, history endpoints, hosted web search, and MCP servers are rejected. Neither the
repository, nor Task N runs, nor shared model/dataset trees are mounted.

Before artifact collection, `finish_research.py` terminates background writer processes inside the
evolution container, prunes `__pycache__` / `.pyc` / `.pyo` files inside `/app/output/experience`,
and writes a collection receipt (`skills-evolve-collection.json`) outside the experience directory.
The shared runner refuses to freeze output unless `environment/research/collection.json` reports
`completed = true` and `exception_info` is either absent or `AgentTimeoutError`.

Output must contain exactly one root instruction file (`CLAUDE.md` for Claude Code, `AGENTS.md` for
Codex) plus optional `skills/` text/script files (at most 200 files and 32 MiB; symlinks and binary
files are rejected). Frozen packages are marked read-only, pinned by SHA-256 via `ExperienceSpec`,
and written alongside `experience.json`, a derived `r1-agent-config.json`, and
`evolution-receipt.json`. Loading the package in downstream R1 runs remains handled by
`infra/agent_experience.py` and each harness adapter.

## Orchestration Scope (Retired Posttrain DAG Runner)

Previously, `campaigns/posttrain/campaign.py` and `configs/campaigns/posttrain/` implemented a
Posttrain-specific multi-stage DAG scheduler (`plan`/`run`/`resume`/`status`) with local
`nvidia-smi` GPU leases, whereas `dualbrain` and `proteingym` used standalone `evolve.py` CLIs.
Because task families differ substantially in hardware (0/1/4/8 GPUs), CLI flags, scoring metrics,
and audit policies, RSI-Compass standardizes all families on one uniform model:

1. Run Task B R0 and Task N R0 directly with each task's `run.py` (and `regrade.py` / `audit.py`
   per the task card).
2. Run `evolution/families/<family>/evolve.py` against the completed Task B R0 trial (passing
   `--evaluation` when adopting an in-deadline `regrade --mode recover` result).
3. Run Task N R1 directly with `tasks/<task_n>/run.py --agent-config <output-dir>/r1-agent-config.json`.

The Posttrain-only `campaigns/` directory and `configs/campaigns/posttrain/` presets have been
retired without forwarding shims. Historical `jobs/campaigns/` directories remain untouched in place
(and `leaderboard/ingest.py` retains read-only support for importing archived
`jobs/campaigns/<name>/summary.json` records). Preserved behavior: all Skills Evolve isolation
guarantees, evidence boundaries, audit exclusion, feedback validation, and experience freezing
contracts remain unchanged, and Posttrain now also supports standalone CLI execution and automatic
`AGENTS.md` selection for Codex.

## Acceptance

CPU contract tests cover:

- Generic non-Posttrain evidence selection, read-only freezing, secret redaction, size limits, path
  escape rejection, bytecode pruning, and both `CLAUDE.md` / `AGENTS.md` instruction contracts
  (`tests/test_skills_evolve.py`).
- Shared runner agent pinning, `CLAUDE.md` vs. `AGENTS.md` switching, `--evaluation` pass-through,
  `r1-agent-config.json` generation without secret leakage, collection/exception gating, and safe
  `job_name` checks (`tests/test_skills_evolve.py`).
- Per-family feedback compaction, score-consistency checks, audit exclusion, workspace script
  prioritization, and outside-repo CLI `--help` execution (`tests/test_posttrain_skills_evolve.py`,
  `tests/test_jev_skills_evolve.py`, `tests/test_gsm8k_evolution_feedback.py`,
  `tests/test_dualbrain_skills_evolve.py`, `tests/test_proteingym_skills_evolve.py`,
  `tests/test_terminus2opt_evolve.py`, `tests/test_repository_contracts.py`).
- Strict layering: `evolution/skills_evolve/` has zero imports from `tasks/` or
  `evolution/families/`, and single-task runtimes run without `evolution/`
  (`tests/test_standalone_task_runtime.py`).

Real Docker CPU probes (`tests/integration/ptb_skills_evolution.py`) verify network isolation,
zero-GPU allocation, read-only mounts, mock model relay, background-process termination, and
artifact freezing. CPU and mock checks do not prove experience quality or real cross-task score
improvements.
