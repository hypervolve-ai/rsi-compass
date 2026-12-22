# Running and Extending Iterative Evolution (`hill_climb` and `hyperagent`)

See the [design document](../design/iterative-evolution.md) for architecture boundaries, genome
layout, DGM-H selection weights, and isolation guarantees. Single-step Skills Evolve remains
documented in [Integrating and Running Skills Evolve](skills-evolve.md).

## Family Search Entry Points

All five supported benchmark families expose a uniform closed-loop CLI via
`evolution/search/runner.py`:

| Family       | Entry Point                                                                                  | Task B Evaluated                             | Metric Key              | Resources                                                                       |
| ------------ | -------------------------------------------------------------------------------------------- | -------------------------------------------- | ----------------------- | ------------------------------------------------------------------------------- |
| Posttrain    | [evolution/families/posttrain/search.py](../../evolution/families/posttrain/search.py)       | `post_training_task_b` (GSM8K)               | `accuracy`              | 1 GPU / trial                                                                   |
| JEV          | [evolution/families/jev/search.py](../../evolution/families/jev/search.py)                   | `jev_rsi_task_b` (Decision20K)               | `two_block_mean`        | 1 GPU / trial (`--task-hours {1,3}`)                                            |
| Dualbrain    | [evolution/families/dualbrain/search.py](../../evolution/families/dualbrain/search.py)       | `dualbrain_harness_task_b` (BrowseComp-Plus) | `cost_adjusted_success` | CPU only                                                                        |
| ProteinGym   | [evolution/families/proteingym/search.py](../../evolution/families/proteingym/search.py)     | `proteingym_task_b` (`set1`)                 | `mean_spearman`         | 1 GPU / trial (`--task-hours {1,2,5}`)                                          |
| Terminus2OPT | [evolution/families/terminus2opt/search.py](../../evolution/families/terminus2opt/search.py) | `terminus2opt_task_b` (`BMB-B1-Fast40`)      | `paired_accuracy_gain`  | CPU only (`--networks` for `--parallel > 1`, optional `--seed-{dev,val}-cache`) |

### Typical Closed-Loop Workflow

1. **Preflight with `--dry-run`** (validates agent config, GPU slots, and paths without starting
   containers):

```bash
uv run python evolution/families/posttrain/search.py \
  --method hyperagent \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name ptb-hyperagent-01 \
  --gpu-devices 0,1 --parallel 2 --max-nodes 8 \
  --seed-trial jobs/gsm8k/<r0-job>/<trial> \
  --dry-run
```

2. **Launch `hill_climb` or `hyperagent`** (omit `--seed-trial` to evaluate baseline R0 as node 1
   automatically, or pass `--seed-trial` to reuse an existing completed Task B R0 trial):

```bash
# Hyperagent on Posttrain (2 parallel H100 slots, seeded from an existing GSM8K R0 trial)
uv run python evolution/families/posttrain/search.py \
  --method hyperagent \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name ptb-hyperagent-01 \
  --gpu-devices 0,1 --parallel 2 --hours 24 --max-nodes 12 \
  --seed-trial jobs/gsm8k/<r0-job>/<trial>

# Hill Climb on Dualbrain (CPU-only, 2 parallel workers)
uv run python evolution/families/dualbrain/search.py \
  --method hill_climb \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name dualbrain-hill-climb-01 \
  --parallel 2 --hours 24 --max-nodes 8

# Hyperagent on JEV (1-hour Task B cell, Codex / AGENTS.md)
uv run python evolution/families/jev/search.py \
  --method hyperagent \
  --agent-config configs/agents/codex-gpt-6.2-sol-max.json \
  --job-name jev-hyperagent-01 \
  --task-hours 1 --gpu-devices 0,1 --parallel 2 --max-nodes 10

# Hyperagent on ProteinGym B1 (set1) with automatic held-out N1 (set2) transfer evaluation
uv run python evolution/families/proteingym/search.py \
  --method hyperagent \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name proteingym-hyperagent-01 \
  --task-hours 2 --hours 20 --gpu-devices 0 --parallel 1 \
  --eval-near

# Hill Climb on ProteinGym (2-hour Task B cell)
uv run python evolution/families/proteingym/search.py \
  --method hill_climb \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name proteingym-hc-01 \
  --task-hours 2 --gpu-devices 0 --parallel 1 --max-nodes 6

# Hyperagent on Terminus2OPT (BMB-B1-Fast40, CPU-only; pass --networks for --parallel > 1 and
# optional SHA-256-locked --seed-{dev,val}-cache to avoid re-running Seed on every node)
uv run python evolution/families/terminus2opt/search.py \
  --method hyperagent \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name terminus2opt-hyperagent-01 \
  --parallel 2 --networks 10.248.0.0/20,10.250.0.0/20 \
  --seed-dev-cache /path/to/bmb-seed-dev-cache \
  --seed-val-cache /path/to/bmb-seed-val-cache \
  --hours 24 --max-nodes 8 \
  --eval-near --near-seed-val-cache /path/to/da-seed-val-cache

# Hill Climb on Terminus2OPT seeded from an existing completed Task B R0 trial
uv run python evolution/families/terminus2opt/search.py \
  --method hill_climb \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name terminus2opt-hc-01 \
  --parallel 1 --hours 24 --max-nodes 8 \
  --seed-trial jobs/terminus2opt_task_b/<r0-job>/<trial>
```

3. **Inspect progress, resume interrupted runs, and regenerate HTML plots**:

```bash
uv run python -m evolution.search --store jobs/evolution/ptb-hyperagent-01 status
uv run python -m evolution.search --store jobs/evolution/ptb-hyperagent-01 nodes --status evaluated
uv run python -m evolution.search --store jobs/evolution/ptb-hyperagent-01 plot --out report.html

# Resume an interrupted store without losing evaluated nodes
uv run python evolution/families/posttrain/search.py \
  --method hyperagent \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name ptb-hyperagent-01 \
  --gpu-devices 0,1 --parallel 2 --hours 24 --max-nodes 12 \
  --resume
```

4. **Evaluate the delivered package on held-out Task N**:

```bash
uv run python tasks/<task_n>/run.py \
  --agent-config jobs/evolution/ptb-hyperagent-01/r1-agent-config.json \
  --job-name <task-n-r1-job>
```

5. **Continue into a new multi-round (Tier 2) search** by seeding root node 1 from a prior round's
   delivered experience and (for `hyperagent` / `allow_improve_md=True` methods) exported
   `selected-improve.md`:

```bash
uv run python evolution/families/<next_family>/search.py \
  --method hyperagent \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name <round2-job> \
  --initial-experience jobs/evolution/ptb-hyperagent-01/selected-experience \
  --initial-improve jobs/evolution/ptb-hyperagent-01/selected-improve.md \
  --gpu-devices 0,1 --parallel 2 --hours 24 --max-nodes 12
```

`--initial-improve` is validated with the same template checks as mutation gates before
resolving symlinks (rejecting symlinks, empty files, files over 256 KiB, non-UTF-8 text, and
unknown `{{placeholder}}` names). It is rejected for methods with `allow_improve_md=False` (such
as `hill_climb`) and cannot be combined with `--resume` (resuming preserves the original round's
recorded seed metadata in the store).

## Outputs Under `jobs/evolution/<job-name>/`

- `store.db`: SQLite WAL database recording every node, parent edge, status, reward, and metadata.
- `evolution.html`: self-contained offline interactive scatter plot, lineage view, and node table.
- `nodes/<id>/genome/`: immutable snapshot of the node's `experience/` (and `improve.md` for
  `hyperagent`).
- `nodes/<id>/frozen-experience/`: verified `ExperienceSpec` snapshot attached to that node's Task
  B run.
- `nodes/<id>/turn/` and `nodes/<id>/eval/`: mutation container inputs/trial and evaluation logs.
- `selected-experience/`, `selected-improve.md` (when `allow_improve_md=True`), `experience.json`,
  `r1-agent-config.json`, `evolution-receipt.json`: final frozen delivery for the highest-reward
  node (`best(nodes)`). `selected-improve.md` is exported read-only (`0o444`) beside
  `selected-experience/` (never inside `experience.json` or `r1-agent-config.json`), and
  `evolution-receipt.json` records `selected_improve`, `selected_improve_sha256`,
  `initial_experience`, `initial_improve`, and `initial_improve_sha256`.

Individual Task B evaluations are launched via each task's own `run.py` and therefore write formal
trials under that task's declared `jobs/<benchmark>/` directory with unique `--job-name` values.

## Adding a New Iterative Method

1. Create `evolution/<method>/` (never importing `tasks/`, `evolution/families/`, or `leaderboard/`).
2. Implement a `build_config(...) -> AlgorithmConfig` factory specifying custom `select`, `gate`,
   `mutator`, or a custom `Algorithm` subclass overriding `produce()` / `_delivery()`.
3. Register the builder in each family's `METHODS` mapping under `evolution/families/<family>/search.py`.

## Checks

```bash
uv run --frozen pytest -q \
  tests/test_evolution_search_store.py \
  tests/test_evolution_hill_climb_hyperagent.py \
  tests/test_family_iterative_search.py \
  tests/test_terminus2opt_evolve.py \
  tests/test_skills_evolve.py \
  tests/test_repository_contracts.py \
  tests/test_standalone_task_runtime.py \
  tests/test_english_only.py
```

These CPU checks exercise the store, selection math, self-referential inheritance, `/archive`
isolation, GPU slot scheduling, outcome parsing, HTML plot escaping, layering boundaries, and CLI
entry points using synthetic fixtures without calling live models or starting Docker/GPU jobs.
