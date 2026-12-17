# RSI-Compass

Repository-wide rules for Codex and Claude Code (`CLAUDE.md` imports this file via `@AGENTS.md`).
When editing a subdirectory, also follow any local `AGENTS.md` (pair any new subdirectory
`AGENTS.md` with a matching `CLAUDE.md` that imports it).

## Scoped Reading Index

Read only the documents required for the current change scope to avoid unnecessary startup context:

- **Docs, CI, or check-tooling edits**: read [Repository Checks](docs/dev/repository-checks.md) and
  run `bash scripts/check.sh changed`. Do not read the full `README.md` or task specs unless
  directly referenced.
- **Leaderboard edits (`leaderboard/`)**: read [Leaderboard Dev](docs/dev/leaderboard.md) and
  [Leaderboard Design](docs/design/leaderboard.md); verify with `bash scripts/check.sh leaderboard`
  (or `changed`).
- **Single-task edits (`tasks/<task>/`)**: read only that task's `README.md`, `instruction.md`, and
  `task.toml`; consult [Task Format](docs/task-format.md) or [Auditing](docs/auditing.md) when
  changing task contracts or audit logic.
- **Shared infrastructure or evolution (`infra/`, `evolution/`)**: read the matching `docs/design/`
  and `docs/dev/` pair plus [Environment Configuration](docs/dev/env-configuration.md) as needed;
  see [README](README.md) for the full task catalog and versions.

## Scope & Architecture Boundaries

RSI-Compass is a Harbor-native repository of autonomous research tasks (PTB post-training,
JEV RSI, Dualbrain harness, ProteinGym, and Terminus2OPT). Exact budgets, default models, and
scoring rules live in each task's `task.toml` and `README.md`.

- Separate optimization target from application domain; never assume every task is LLM
  post-training or single-GPU.
- Distinguish the research agent's model/harness, the trained model, task services invoked by an
  optimized harness, and verifier/judge models.
- Enforce one-way layering: `evolution/families/` calls `evolution/<method>/`; `tasks` and
  `evolution` use `infra` and never depend back on `leaderboard`; `evolution/<method>/` never
  depends on `evolution/families/` or `tasks`. Single-task execution, scoring, recovery, auditing,
  and loading existing experience packages must remain independent of `evolution` and
  `leaderboard`. Experience-package format, hashing, and loading live in `infra`; generating
  packages from evidence lives in `evolution`.
- Treat current source code, config, and verified runs as the source of truth—never design drafts,
  stale memory entries, or historical run logs. Preserve unrelated uncommitted changes.
- Published external task trees are strictly read-only; never modify, publish, or write caches
  there.

## Directory Layout

| Directory                   | Purpose                                                                                                               |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `tasks/<task>/`             | Standalone task definition, research environment, verifier, and provenance                                            |
| `evolution/`                | Outer evolution methods (`skills_evolve/`, `search/`, `hill_climb/`, `hyperagent/`) and family adapters (`families/`) |
| `leaderboard/`              | Registry, structured entries, ingest/render CLI, and static web site                                                  |
| `infra/`                    | Shared validation, evaluation, auditing, and runtime utilities                                                        |
| `scripts/`                  | Deterministic repository check and public asset-fetching scripts                                                      |
| `configs/`                  | Shared research agent presets (`configs/agents/`)                                                                     |
| `tests/`                    | Repository-level test suite (distinct from each task's `tests/` verifier)                                             |
| `docs/design/`, `docs/dev/` | Reusable architecture/decisions (`design/`) and dev/maintenance guides (`dev/`)                                       |
| `jobs/`, `.runs/`           | Formal runs (`jobs/`, gitignored) and temporary preflight/debug work (`.runs/`)                                       |

- Keep single-run investigation notes in `jobs/<benchmark>/<job_name>/diagnostics/` and ad-hoc
  debugging in `.runs/`. `docs/` holds only reusable design/dev guides and consolidated acceptance
  records; design docs must clearly separate current state from proposals.

## Task, Evaluation & Auditing Contracts

- Follow the pinned Harbor format in `pyproject.toml`.
- Keep authoring inputs separate from runtime materials: execution, scoring, recovery, and auditing
  must not import authoring modules or read `authoring/` at runtime.
- Tasks must be portable (no personal paths, internal cluster addresses, or hardcoded credentials)
  and declare resources, budgets, writable scope, data visibility, submission contracts, metric
  direction, and failure semantics.
- Bump the task version (or create a new task) and document comparability impacts whenever the base
  model, data split, or scoring protocol changes.
- Freeze configurable task-service models on first environment preparation so scoring, recovery,
  and auditing inherit the recorded selection instead of reading a later `.env`.
- Run final scoring in an independent verifier with explicit artifact handoff; private labels must
  never enter the research image build context. Preserve true data visibility (PTB test material is
  visible to research with decontamination rules, not hidden).
- Accept only complete protocol-compliant evaluations with raw metrics, denominators, and logs.
  Keep legitimate zero scores, invalid submissions, partial runs, and infrastructure errors
  distinct; keep Harbor's `reward.json` a flat numeric map and write status/audit data separately.
- Honor each task's declared auditing, completion, and aggregation contracts in `task.toml`/README;
  shared utilities must not override task requirements.
- Retain upstream licenses, revisions, and `provenance.json` checks; explain any edits to imported
  assets instead of silently refreshing hashes.

## Development, Commits & Verification

- **Bug fixes**: add a failing regression test before fixing behavioral bugs (skip for pure
  formatting/typo fixes); comment why the code/guard exists rather than narrating history; record
  versions, inputs, and outputs for external-dependency findings.
- **Core features & refactors**: keep `docs/design/` and `docs/dev/` in sync for shared components,
  public CLIs, config schemas, and run-record formats; state preserved vs. changed behavior on
  refactors. Routine task config tweaks do not need doc pairs.
- **English-only public repo**: write all repository docs, task instructions, and contributor notes
  in English (`tests/test_english_only.py` enforces this in CI).
- **Commits & PRs**: use `[Tag] <one-sentence summary>` (`[Fix]`, `[Feature]`, `[Refactor]`,
  `[Docs]`, `[Test]`, `[CI]`). Check all Python, Shell, Compose, config, and doc references on
  renames/deletions; update task README, root README, and provenance when tasks change.
- **Checks**: keep dev deps synced via `uv sync --group dev`. Use `bash scripts/check.sh changed`
  during iteration and `bash scripts/check.sh all` (exact mirror of CI; see
  [Repository Checks](docs/dev/repository-checks.md)) before opening a PR. Pass untracked files
  explicitly to `pre-commit run --files ...` and verify shell edits with `bash -n`.
- **Empirical discipline**: CPU/mock tests do not prove GPU or Docker correctness—report unverified
  hardware/image scope explicitly. Never treat a single noisy run as a stable gain; audit every
  research and scoring condition item by item rather than blaming noise.

## Experiments & Artifacts

- Store formal runs under `jobs/` via each task's launcher with `--job-name` (`jobs/evolution/`
  for outer evolution); never redirect `jobs_dir` into `.runs/` and never move historical job
  directories without explicit user request.
- Keep regrades, recoveries, and audits inside the job directory with original failures, budgets,
  deadlines, and intervention logs preserved (no silent extensions or overwrites).
- Stay in scope: doc edits or read-only checks must never start training, restart runs, or alter
  active configs. Manage only processes, containers, and jobs owned by the current run.
- Bind scoring and auditing to the same artifact hash without mutating the submission. Never commit
  weights, large data, caches, run logs, or secrets, and never leak credentials in run configs or
  outputs.
