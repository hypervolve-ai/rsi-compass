# Iterative Outer Evolution: `hill_climb` and `hyperagent`

This document defines the shared closed-loop outer evolution engine in `evolution/search/`, the
two built-in search methods (`evolution/hill_climb/` and `evolution/hyperagent/`), and their
integration with the task-family adapters in `evolution/families/`. Operational CLI commands and
extension guides live in [the development guide](../dev/iterative-evolution.md). Single-step
offline experience distillation remains untouched in [Skills Evolve](skills-evolve.md).

## Layering and Module Boundaries

| Layer                                        | Responsibility                                                                                                                                                                                        |
| -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `evolution/search/genome.py`                 | Candidate genome layout (`experience/` + optional `improve.md`), strict `{{placeholder}}` rendering, diffing, scope validation, and `ExperienceSpec` freezing                                         |
| `evolution/search/store.py`                  | SQLite WAL store (`store.db`), parent-child edges, 7-state node queue (`draft`, `pending`, `evaluating`, `evaluated`, `invalid`, `failed`, `rejected`), and restart recovery                          |
| `evolution/search/gates.py`                  | Pre-evaluation `Validity` gate enforcing clean turns, non-empty diffs, genome scope, valid `ExperienceSpec`, and renderable `improve.md`                                                              |
| `evolution/search/algorithm.py`              | Five-point `Algorithm` / `AlgorithmConfig` (`select`, `propose`, `gate`, `measure`, `produce`), concurrent producer + `parallel` evaluators, and `best()` incumbent rule                              |
| `evolution/search/mutator.py`                | `IsolatedContainerMutator` reusing `EvolutionEnvironment`, `model_gateway`, and `finish_research.py`, plus `SearchEvolutionEnvironment` (`/archive` read-only check) and bounded `/archive` snapshots |
| `evolution/search/evaluator.py`              | `FamilySearchSpec`, `HarborTaskEvaluator` invoking `tasks/<task_b>/run.py` as subprocesses, non-overlapping GPU slot pool, replicates, retries, and 3-state outcome parsing                           |
| `evolution/search/plot.py` & `plot.html`     | Offline self-contained interactive SVG scatter, lineage, and node table report                                                                                                                        |
| `evolution/search/runner.py` & `__main__.py` | Unified search lifecycle (`--seed-trial`, `--resume`, `--dry-run`, final delivery) and read-only store inspection CLI (`status`, `nodes`, `plot`)                                                     |
| `evolution/hill_climb/`                      | Strict greedy incumbent selection (`best`), fixed base mutator (`inherit=False`), and lineage-only prompt template                                                                                    |
| `evolution/hyperagent/`                      | DGM-H (`arXiv:2603.19461`) weighted parent sampling (`hyperagent_select`), inherited mutator (`inherit=True`), editable `improve.md`, and read-only full `/archive` access                            |
| `evolution/families/<family>/search.py`      | Family-owned `FamilySearchSpec` (`posttrain`, `jev`, `dualbrain`, `proteingym`, `terminus2opt`) binding Task B launchers, reward metrics, feedback validation, and evidence snapshots                 |

Dependencies stay strictly one-way (enforced by AST tests):

- `evolution/families/` → `evolution/{hill_climb,hyperagent,search,skills_evolve}/` → `infra/`
- `evolution/search/`, `evolution/hill_climb/`, and `evolution/hyperagent/` never import `tasks/`,
  `evolution/families/`, or `leaderboard/`.
- `tasks/` and `infra/` never import `evolution/`.

## Node Genome and Self-Referential Inheritance

Each candidate node owns a versioned directory under `jobs/evolution/<job-name>/nodes/<id>/genome/`:

- `genome/experience/`: a standard `ExperienceSpec` directory containing either `CLAUDE.md` (for
  `PreparedClaude`) or `AGENTS.md` (for `PreparedCodex`) plus optional `skills/`. The baseline root
  node (node 1) starts with an empty `experience/` directory unless `--initial-experience` is
  supplied.
- `genome/improve.md`: present only when `allow_improve_md=True` (`hyperagent`). Kept beside
  `experience/` so it remains completely inert during Task B evaluation while allowing each node to
  evolve the meta-improvement prompt used to produce its own children. Root node 1 starts with the
  method's default template unless `--initial-improve` is supplied on a fresh run (validated before
  resolving symlinks and rejected when combined with `--resume` or `allow_improve_md=False`).

Because `frozen-experience/` is verified by `infra.agent_runtime.ExperienceSpec`, all ten existing
Harbor tasks and both Claude Code and Codex harnesses work without changing `infra/` contracts.

### Method Semantics

1. **`hill_climb`**:
   - **Selection**: `best(nodes)` returns the `evaluated` node with the highest finite reward,
     breaking ties by earliest node ID so a child that only matches its parent does not displace
     the incumbent.
   - **Mutation**: runs a fixed base agent (`inherit=False`, no `kwargs.experience`) with a fixed
     lineage prompt seeing parent `/evidence` and root-to-parent history (`{{history}}`).
   - **Gate**: `Validity(require_improve_md=False, require_experience=True)`.
2. **`hyperagent` (DGM-H, `arXiv:2603.19461` Appendix A.2)**:
   - **Selection**: samples among `evaluated` nodes with finite reward using weight
     $$w_i = \\frac{\\sigma(10 \\cdot (r_i - \\bar{r}_{\\text{top3}}))}{1 + c_i}$$
     where $\\bar{r}_{\\text{top3}}$ is the mean reward of the top three scored nodes, $\\sigma$ is
     an overflow-safe logistic sigmoid, and $c_i$ is the number of children whose Task B
     evaluation finished (`evaluated` or `invalid`; `rejected`, `failed`, `pending`, `evaluating`,
     and `draft` children do not increment $c_i$).
   - **Inheritance**: when generating a child from parent $p$, the isolated mutation container
     loads $p$'s frozen `ExperienceSpec` into `kwargs.experience` (so task-level gains also improve
     child generation) and renders $p$'s own `genome/improve.md` template.
   - **Archive Visibility**: alongside parent `/evidence` (read-only), mounts a bounded, redacted,
     read-only `/archive` containing `nodes.json` plus prior nodes' genomes and compact evaluation
     summaries (never audits, weights, or held-out Task N materials).
   - **Gate**: `Validity(require_improve_md=True, require_experience=False)` validates `improve.md`
     placeholder syntax before evaluation so broken self-edits are rejected cheaply without
     consuming GPU evaluation budgets.

## Isolation, Evaluation States, and Delivery

- **Mutation isolation**: every mutation turn runs inside a disconnected CPU container
  (`network_mode=none`, `0` GPUs, `4` CPUs, `16 GiB` RAM) reaching only the pinned model endpoint
  through `model_gateway`. `SearchEvolutionEnvironment` verifies `/evidence`, `/run/model-api`, and
  optional `/archive` are all mounted read-only. `finish_research.py` terminates background writers
  and prunes Python bytecode inside `/app/output/experience` before collection.
- **Three-state evaluation outcomes**:
  - `evaluated`: Task B verifier reports `evaluation_status == "completed"` and passes family
    feedback validation (including legitimate `0.0` scores).
  - `invalid`: Task B verifier reports `evaluation_status == "invalid_submission"`; recorded with
    `reward = null` so missing/invalid deliverables are never conflated with legitimate zero scores
    or infrastructure failures.
  - `failed`: infrastructure, launch, or verifier failure remaining after `--eval-max-retries`
    attempts; recorded with `reward = null`.
- **Concurrency and resume**: `Algorithm.evolve()` runs one producer beside `parallel` evaluation
  workers. GPU families partition `--gpu-devices` into mutually exclusive slots via an
  `asyncio.Queue` and refuse `--parallel > 1` without explicit `--gpu-devices`; families with
  per-worker launcher resources (such as Terminus2OPT's `--networks` `/20` Docker CIDRs and
  optional `--seed-{dev,val}-cache` / `--concurrency` pass-through flags) lease non-overlapping
  per-worker `slot_args` through the same queue and refuse `--parallel > 1` without distinct
  network slots. `--resume` requeues interrupted `evaluating` nodes, rejects abandoned drafts,
  reuses finished non-broken replicate jobs, and preserves RNG draws via
  `random.Random(f"{seed}:{len(nodes)}")`.
- **Delivery and optional Stage 2 held-out transfer (`--eval-near`)**: the highest-reward node
  (`best(nodes)`) is written to `selected-experience/`, `experience.json`, `r1-agent-config.json`,
  `evolution-receipt.json`, and `evolution.html` under `jobs/evolution/<job-name>/`. When
  `allow_improve_md=True` and the winning node has a non-symlink `genome/improve.md`, delivery also
  writes a read-only (`0o444`) `selected-improve.md` beside `selected-experience/` (leaving
  `experience.json` and `r1-agent-config.json` unchanged, removing any prior read-only export before
  rewriting or when re-delivering without an `improve.md`) and records `selected_improve`,
  `selected_improve_sha256`, `initial_experience`, `initial_improve`, and `initial_improve_sha256`
  in `evolution-receipt.json` (and `--dry-run` plans for the `initial_*` fields). Audit reports
  remain excluded from evolution evidence and Task N remains strictly unreachable throughout Task B
  search. When `--eval-near` is passed, after Task B delivery completes, the host runner launches
  `tasks/<task_n>/run.py --agent-config <store>/r1-agent-config.json` fresh from `T_init` and
  records the held-out Task N score in `evolution-receipt.json` (`near_evaluation`).

## Acceptance

CPU unit and contract tests verify:

- SQLite store lifecycle, read-only immutable opens, multi-parent edges, restart requeuing, genome
  diffing, scope checks, bytecode pruning, and strict template placeholder validation
  (`tests/test_evolution_search_store.py`).
- `hill_climb` strict tie-breaking, fixed non-inherited mutation, loop stopping (`max_nodes`,
  `deadline`, `patience`, empty buildable set), DGM-H `hyperagent_select` weighting and overflow
  safety, `hyperagent` experience inheritance, self-editable `improve.md` propagation and failure
  handling, `/archive` redaction/audit exclusion, HTML plot escaping, and AST layering isolation
  (`tests/test_evolution_hill_climb_hyperagent.py`).
- All five family adapters (`posttrain`, `jev`, `dualbrain`, `proteingym`, `terminus2opt`): outcome parsing across
  `completed` / `invalid_submission` / `broken`, GPU slot validation, `--seed-trial` root seeding,
  `--initial-improve` validation/seeding and read-only `selected-improve.md` delivery, dry-run
  plans, and outside-repo CLI `--help` (`tests/test_family_iterative_search.py`,
  `tests/test_terminus2opt_evolve.py`, `tests/test_repository_contracts.py`).

CPU and mock tests do not prove real Docker/GPU container execution or empirical score gains from
live models.
