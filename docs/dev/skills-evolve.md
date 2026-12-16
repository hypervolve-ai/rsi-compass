# Integrating Skills Evolve

See the [Design Document](../design/skills-evolve.md) for method scope and responsibilities. Shared code resides in `evolution/skills_evolve/`, while each campaign supplies its own `evolve.py`.

## Evidence Preparation

`EvidenceSnapshot(source, destination, secrets=(), max_file=..., max_total=...)` does not scan source directories automatically. Callers must select files explicitly, adding required files first and optional files afterward:

```python
from evolution.skills_evolve.evidence import EvidenceSnapshot

snapshot = EvidenceSnapshot(source_trial, evidence_dir, secrets=known_secrets)
snapshot.copy(source_trial / "agent/trajectory.json", "trajectory.json", required=True)
snapshot.copy(source_trial / "measurements.csv", "science/measurements.csv", required=True)
snapshot.add_text("analysis-input.json", prepared_feedback, required=True)
receipt = snapshot.freeze(feedback={"source": "science"})
```

- `copy()` returns the raw text for the campaign to parse and validate while redacting known secrets before writing to disk. Missing, out-of-bounds, non-text, or oversized optional files are recorded as omitted and return `None`; required files fail on any of those conditions.
- `add_text()` accepts campaign-generated text and applies the same redaction and size checks. Output paths must be safe relative paths, must not collide, and must not occupy the root `evidence.json`.
- By default, optional files are capped at 2 MiB and total evidence at 32 MiB; required files may exceed the optional per-file cap but must stay within the total budget.
- `freeze()` writes the manifest and marks the snapshot read-only. It returns `tree_sha256`, `files`, `omitted`, and caller metadata; caller metadata must not overwrite these identity fields or contain credentials.

The campaign owns the correctness of feedback sources, sample coverage, metrics, and derived content; the shared evolution method does not interpret scoring protocols on its behalf. See [campaigns/posttrain/evolve.py](../../campaigns/posttrain/evolve.py) and [campaigns/posttrain/feedback.py](../../campaigns/posttrain/feedback.py) for the Posttrain integration, and [campaigns/proteingym/evolve.py](../../campaigns/proteingym/evolve.py) and [campaigns/proteingym/feedback.py](../../campaigns/proteingym/feedback.py) for the standalone ProteinGym Task B evolution integration.

### ProteinGym Task B Standalone Runner

`campaigns/proteingym/evolve.py` distills a frozen experience package (`CLAUDE.md` or `AGENTS.md` plus optional `skills/`) from a verified ProteinGym Task B trial (`set1`, 45-minute default CPU-only evolution budget) without reading audit reports or Task N materials, and writes an `r1-agent-config.json` with verified `kwargs.experience` for downstream Task N runs:

```bash
uv run python campaigns/proteingym/evolve.py \
  --source-trial jobs/proteingym_task_b/<job>/<trial> \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name proteingym-skills-evolve-01 \
  --output-dir jobs/campaigns/proteingym-skills-01/evolve
```

## Building, Running, and Freezing

```python
from evolution.skills_evolve.runtime import (
    build_evolution_task, evolution_job_config, freeze_experience,
)

build_evolution_task(
    task_dir, pinned_image, seconds,
    guidance=experiment_specific_guidance,
    instruction_file="AGENTS.md",  # or CLAUDE.md (default)
)
```

`guidance` is required and documents which evidence files are readable, how to analyze them, and the task's data constraints. The shared prompt adds untrusted-evidence handling, the output schema of one instruction file plus `skills/`, the prohibition against modifying research weights or harness code, and the requirement to stop background work before finishing. Do not place task-specific audit or final-test policies in the shared prompt.

Warm the CLI cache via `prepare_offline_cli()`, construct the job via `evolution_job_config(..., gateway_mount=mount)` inside the `model_gateway()` context manager, and execute it with the standard Harbor command. The generated environment class path is `evolution.skills_evolve.environment:EvolutionEnvironment`. Evolution runs continue to write under `jobs/evolution/` without altering formal output locations of research tasks.

After execution, the caller must verify that `environment/research/collection.json` reports `completed=true`, check for errors per its own protocol, and then call `freeze_experience(collected_package, frozen_destination)`. That helper validates and freezes the package only; it does not substitute for completion checks. Its return value can be passed directly as `kwargs.experience` to existing agents. The in-container cleanup receipt is collected to `artifacts/app/output/skills-evolve-collection.json` and is excluded from the frozen experience package.

Posttrain command execution, original-budget recovery, failure recording, and experience loading remain managed by `campaign.py`. Legacy module entry points have moved into `evolution/skills_evolve/`; old run configs and plans are not rewritten automatically so original evidence and code identities stay intact. Old campaigns should be resumed from a workspace with their original source tree; new plans recursively freeze Python files under `campaigns/` and `evolution/`. Experience package format and hashing are unchanged, and loading an existing package directly via `kwargs.experience` requires only the task and `infra`.

## Checks

```bash
uv run --frozen pytest -q tests/test_skills_evolve.py tests/test_ptb_skills_campaign.py \
  tests/test_proteingym_skills_evolve.py tests/test_gsm8k_evolution_feedback.py \
  tests/test_evolution_model_relay.py tests/test_standalone_task_runtime.py
uv run --frozen python tests/integration/ptb_skills_evolution.py \
  --output .runs/skills-evolve-probe-unique --image '<digest-pinned-image>'
```

The Docker probe uses a local mock model server and synthetic materials, without calling real research models or using GPUs. It spawns a delayed background writer inside the container, verifies that it is terminated before collection, and confirms the collected artifact freezes cleanly.

2026-12-01: Passed the real Docker CPU probe using the repository's pinned Harbor 0.26.0 and the digest-pinned image from the Posttrain config—the new environment class loaded cleanly, evidence was read-only, networking was `none` with no GPU, local mock model calls succeeded, the cleanup receipt recorded the PID of the spawned background writer, and the output collected and froze cleanly. This verifies the execution and collection pipeline and does not reflect experience quality from a real model.

2026-12-02: Re-verified `evolution.skills_evolve.environment:EvolutionEnvironment` after directory migration using the same Harbor version and digest image: the real Docker CPU probe passed with offline isolation, no GPU, read-only evidence, local mock model relay, background writer termination, and experience package freezing all preserving prior behavior. No real research model was called, and neither GPU research nor final scoring was re-run.
