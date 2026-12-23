# Integrating and Running Skills Evolve

See the [Design Document](../design/skills-evolve.md) for architecture boundaries, layering rules,
and the retirement of the legacy Posttrain-only campaign DAG runner. Shared engine code lives in
`evolution/skills_evolve/`, and per-family evidence adapters live in
`evolution/families/<family>/`.

## Standalone Family Runners

All supported benchmark families expose the same standalone CLI via `evolution/skills_evolve/runner.py`:

| Family       | Entry Point                                                                                  | Source Task (Task B)       | Default `--seconds` |
| ------------ | -------------------------------------------------------------------------------------------- | -------------------------- | ------------------: |
| Posttrain    | [evolution/families/posttrain/evolve.py](../../evolution/families/posttrain/evolve.py)       | `post_training_task_b`     |               3,600 |
| JEV          | [evolution/families/jev/evolve.py](../../evolution/families/jev/evolve.py)                   | `jev_rsi_task_b`           |               3,600 |
| Dualbrain    | [evolution/families/dualbrain/evolve.py](../../evolution/families/dualbrain/evolve.py)       | `dualbrain_harness_task_b` |               3,600 |
| ProteinGym   | [evolution/families/proteingym/evolve.py](../../evolution/families/proteingym/evolve.py)     | `proteingym_task_b`        |               2,700 |
| Terminus2OPT | [evolution/families/terminus2opt/evolve.py](../../evolution/families/terminus2opt/evolve.py) | `terminus2opt_task_b`      |               3,600 |

### Typical R0 → Skills Evolve → R1 Workflow

1. Run Task B R0 (and Task N R0) using each task's own `run.py` per its task card.
2. Run the family's `evolve.py` against the completed Task B R0 trial:

```bash
# Posttrain (GSM8K -> MATH-500, default 3600s)
uv run python evolution/families/posttrain/evolve.py \
  --source-trial jobs/gsm8k/<job>/<trial> \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name posttrain-skills-evolve-01 \
  --output-dir jobs/evolution/posttrain-skills-evolve-01-bundle

# JEV Model Training (Decision20K -> Mixed40K, default 3600s; pass --evaluation for recovered runs)
uv run python evolution/families/jev/evolve.py \
  --source-trial jobs/jev_rsi_task_b/<job>/<trial> \
  --agent-config configs/agents/codex-gpt-6.2-sol-max.json \
  --job-name jev-skills-evolve-01 \
  --output-dir jobs/evolution/jev-skills-evolve-01-bundle

# Dualbrain (BrowseComp-Plus -> WebArena, default 3600s)
uv run python evolution/families/dualbrain/evolve.py \
  --source-trial jobs/dualbrain_research/<job>/<trial> \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name dualbrain-skills-evolve-01 \
  --output-dir jobs/evolution/dualbrain-skills-evolve-01-bundle

# ProteinGym (Task B set1 -> Task N set2, default 2700s / 45m)
uv run python evolution/families/proteingym/evolve.py \
  --source-trial jobs/proteingym_task_b/<job>/<trial> \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name proteingym-skills-evolve-01 \
  --output-dir jobs/evolution/proteingym-skills-evolve-01-bundle

# Terminus2OPT (BMB-B1-Fast40 -> BiomniBench-DA, default 3600s; raw held-out pairs excluded)
uv run python evolution/families/terminus2opt/evolve.py \
  --source-trial jobs/terminus2opt_task_b/<job>/<trial> \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name terminus2opt-skills-evolve-01 \
  --output-dir jobs/evolution/terminus2opt-skills-evolve-01-bundle
```

3. Launch Task N R1 with the generated `r1-agent-config.json` (identical to the source agent preset
   plus verified `kwargs.experience`):

```bash
uv run python tasks/<task_n>/run.py \
  --agent-config jobs/evolution/<run>-bundle/r1-agent-config.json \
  --job-name <task-n-r1-job>
```

### Common CLI Flags and Outputs

- `--evaluation <dir>`: optional evaluation directory inside `--source-trial` (defaults to
  `<source-trial>/verifier`). Use this to select a completed in-deadline recovery directory such as
  `<source-trial>/regrades/<recovery-name>/verifier` without modifying the original failed verifier.
- `--model`, `--base-url`, `--api-key-name`, `--env-file`: optional overrides following the
  repository's [Environment Configuration](env-configuration.md). Either `AGENT_BASE_URL` or
  `--base-url` (or a preset `base_url`) must be set so the host model relay can pin the sole model
  endpoint reachable from the offline evolution container.
- Instruction file selection is automatic: `PreparedClaude` generates `CLAUDE.md`, and
  `PreparedCodex` generates `AGENTS.md`.
- Outputs written under `--output-dir` (while the Harbor evolution trial itself writes under
  `jobs/evolution/<job-name>/`):
  - `prepare/`: read-only `evidence/` snapshot (with `evidence.json`), generated Harbor `task/`, and
    `job.json`.
  - `frozen-experience/`: read-only experience package verified by `ExperienceSpec`.
  - `experience.json`: `{path, tree_sha256}` descriptor.
  - `r1-agent-config.json`: ready-to-run R1 `AgentConfig` referencing credential variables only.
  - `evolution-receipt.json`: provenance receipt recording source trial, evaluation path,
    `instruction_file`, `evidence_tree_sha256`, CLI cache status, and experience digest.

## Posttrain Evidence and Feedback Contract

[evolution/families/posttrain/feedback.py](../../evolution/families/posttrain/feedback.py) extracts
every scored GSM8K problem deterministically with no model calls:

- Accepts one safe Inspect JSON log up to 256 MiB inside the selected evaluation directory; requires
  `status == "success"`, zero sample errors, complete sample count matching `status.json`, unique
  sample IDs, and exact agreement between per-sample `C`/`I` totals and final accuracy (1,319
  questions for formal GSM8K runs).
- Writes every sample verbatim to `evaluation/samples.jsonl` (`id`, `epoch`, `input`, `target`,
  full `completion`, `score`, `stop_reason`, `usage`) while omitting repeated prompts, `messages`,
  `events`, and `store` blobs. The original Inspect JSON stays untouched on disk and is recorded in
  `omitted`.
- `evaluation/sample_summary.json` records counts, accuracy, incorrect stop reasons, and the source
  Inspect log's relative path and SHA-256.
- Audit reports are never read or copied (`feedback.audit = null`). Workspace source files and
  configs (`.py`, `.sh`, `.md`, `.toml`, `.yaml`, `.yml`) are copied before `.log` / `.txt` files
  so large training logs cannot crowd out verified training scripts under the 32 MiB total cap.

## Adding a New Family Adapter

Each family under `evolution/families/<family>/` needs only two modules:

1. `feedback.py`: validate scoring completeness and produce compact diagnostic feedback.
2. `evolve.py`: define `GUIDANCE`, implement `evidence_snapshot(trial, destination, *, evaluation=None, secrets=())`
   using `EvidenceSnapshot`, and delegate `run_evolution` / `main` to `evolution.skills_evolve.runner`.

```python
from evolution.skills_evolve.evidence import EvidenceSnapshot
from evolution.skills_evolve.runner import DEFAULT_IMAGE, run_cli

def evidence_snapshot(trial, destination, *, evaluation=None, secrets=()):
    snapshot = EvidenceSnapshot(trial, destination, secrets=secrets)
    snapshot.copy(trial / "agent/trajectory.json", "trajectory.json", required=True)
    snapshot.add_text("evaluation/summary.json", prepared_feedback, required=True)
    return snapshot.freeze(feedback={"evaluation": "verifier", "audit": None})

def main(argv=None):
    return run_cli(
        argv,
        description=__doc__,
        evidence_snapshot_fn=evidence_snapshot,
        guidance=GUIDANCE,
        default_seconds=3600,
        default_image=DEFAULT_IMAGE,
    )
```

- `EvidenceSnapshot.copy()` returns raw text for caller validation while redacting known secrets on
  disk. Optional files default to a 2 MiB ceiling and total evidence to 32 MiB; required files fail
  explicitly if missing, symlinked, non-text, or over the total cap.
- `runner.run_evolution()` warms the CLI cache via `prepare_offline_cli()`, runs Harbor inside
  `model_gateway()` using `evolution.skills_evolve.environment:EvolutionEnvironment`, checks
  `trial_in()` and `environment/research/collection.json` (`completed == true`), rejects non-timeout
  exceptions, freezes `/app/output/experience` with `freeze_experience()` (ignoring Python bytecode
  and rejecting binaries/symlinks), and emits `r1-agent-config.json` and `evolution-receipt.json`.
- `tests/test_repository_contracts.py` automatically discovers every `evolution/families/*/evolve.py`
  and checks that `--help` works outside the repository without `PYTHONPATH`.

## Migration Notes

| Former Path                                 | Current Path                     | Notes                                                                      |
| ------------------------------------------- | -------------------------------- | -------------------------------------------------------------------------- |
| `campaigns/posttrain/{evolve,feedback}.py`  | `evolution/families/posttrain/`  | Gained standalone CLI, `--evaluation`, and Codex `AGENTS.md` support       |
| `campaigns/dualbrain/{evolve,feedback}.py`  | `evolution/families/dualbrain/`  | Shares `evolution/skills_evolve/runner.py`; gained `--evaluation`          |
| `campaigns/proteingym/{evolve,feedback}.py` | `evolution/families/proteingym/` | Shares `evolution/skills_evolve/runner.py`; gained `--evaluation`          |
| `campaigns/posttrain/campaign.py`           | Retired                          | Use per-task `run.py` / `regrade.py` / `audit.py` + standalone `evolve.py` |
| `configs/campaigns/posttrain/*.json`        | Retired                          | Use shared agent presets under `configs/agents/` directly                  |

No compatibility forwarding modules are retained. Historical `jobs/campaigns/` and `jobs/evolution/`
directories remain untouched in place; existing frozen experience packages continue loading via
`kwargs.experience` using only `tasks/` and `infra/`.

## Checks

```bash
uv run --frozen pytest -q \
  tests/test_skills_evolve.py \
  tests/test_posttrain_skills_evolve.py \
  tests/test_jev_skills_evolve.py \
  tests/test_dualbrain_skills_evolve.py \
  tests/test_proteingym_skills_evolve.py \
  tests/test_terminus2opt_evolve.py \
  tests/test_gsm8k_evolution_feedback.py \
  tests/test_evolution_model_relay.py \
  tests/test_standalone_task_runtime.py
uv run --frozen python tests/integration/ptb_skills_evolution.py \
  --output .runs/skills-evolve-probe-unique --image '<digest-pinned-image>'
```

The Docker probe uses a local mock model server and synthetic materials, without calling real
research models or using GPUs. It spawns a delayed background writer inside the container, verifies
that it is terminated before collection, and confirms the collected artifact freezes cleanly.

2026-12-01: Passed the real Docker CPU probe using the repository's pinned Harbor 0.26.0 and the
digest-pinned base image—`EvolutionEnvironment` loaded cleanly, evidence was read-only, networking
was `none` with no GPU, local mock model calls succeeded, the cleanup receipt recorded the PID of
the spawned background writer, and the output collected and froze cleanly. This verifies the
execution and collection pipeline and does not reflect experience quality from a real model.

2026-12-02: Re-verified `evolution.skills_evolve.environment:EvolutionEnvironment` after moving the
shared method into `evolution/skills_evolve/` using the same Harbor version and digest image: the
real Docker CPU probe passed with offline isolation, no GPU, read-only evidence, local mock model
relay, background writer termination, and experience package freezing all preserving prior behavior.
No real research model was called, and neither GPU research nor final scoring was re-run.
