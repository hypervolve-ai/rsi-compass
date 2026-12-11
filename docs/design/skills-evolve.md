# Skills Evolve: Instruction File and Skill Package Evolution

The implementation lives in `evolution/skills_evolve/`; integration instructions are in the [development guide](../dev/skills-evolve.md).
This method generates a `CLAUDE.md` or `AGENTS.md` file plus an optional `skills/` directory from the evidence a campaign allows it to read.
Skills may include text and helper scripts; research model weights and the harness itself remain unchanged.

## Boundary Between the Method and Campaigns

| Layer                              | Responsibility                                                                                                                                     |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `skills_evolve/evidence.py`        | Copy caller-selected files, validate source path boundaries, redact secrets, enforce size limits, record hashes and omissions, and freeze evidence |
| `skills_evolve/runtime.py`         | Build the Harbor task and job config using caller guidance, validate and freeze the experience package                                             |
| `skills_evolve/environment.py`     | Perform CPU-container network and mount checks, reusing host artifact collection and cancellation handling                                         |
| `skills_evolve/model_relay.py`     | Pre-warm the pinned CLI and provide a restricted channel reaching only the group's research model                                                  |
| `skills_evolve/finish_research.py` | Stop background processes inside this dedicated evolution container and record cleanup results                                                     |
| Campaign's `evolve.py`             | Select source runs and evidence, determine feedback completeness, and compose task-specific analysis prompts                                       |
| Campaign's `campaign.py`           | Schedule pre-/post-evolution experiments, execute evolution jobs, verify collection completion, and load frozen experience packages                |

The shared method does not import campaigns or task assets and does not recognize accuracy, C/I, Inspect, math problems, or audit status.
File types, feedback formats, source/target run boundaries, and which results may participate in learning are decided explicitly by each campaign.
For the Posttrain implementation, see the [campaign design](ptb-skills-campaign.md): it uses only GSM8K research and full per-problem feedback, excluding audit reports and isolating MATH-500; that policy is not an implicit default for other campaigns.

## Execution and Artifacts

The caller first verifies whether research/feedback is complete, prioritizes collecting required evidence, and then adds optional materials.
Evidence comes from caller-declared source roots, rejecting symlinks and escaping paths; generated text also counts toward the size budget.
Duplicate target paths and metadata that would overwrite the evidence manifest are rejected so hash records cannot diverge from actual files.

Evolution defaults to an isolated container with 4 CPUs, 16 GiB RAM, and no GPU, mounting evidence read-only.
The container has no network access and reaches the specified research model via a read-only Unix socket; access to other models, history APIs, hosted search, and MCP is prohibited.
The pinned image and agent identity are provided by the caller. Budgets remain managed by Harbor, and background writers must be stopped upon completion or timeout.
The cleanup script is shipped with the shared method rather than copying any task's script or handling trained-model checkpoints.

Output must contain one and only one root instruction file, plus optional skills. The existing `ExperienceSpec` validates structure and hashes, rejecting symlinks and binary files; packages are capped at 200 files and 32 MiB. Frozen packages are read-only and re-verified before loading.
Claude/Codex installation, conflict checking, and cleanup remain handled by `infra/agent_experience.py` and each harness adapter.
Generation methods are separated from the package contract: `evolution` may call `infra`, whereas single tasks and `infra` do not import `evolution`.
Using a pre-frozen experience package does not require retaining the generation method code or campaign.

This split preserves Posttrain's budget, scoring, and recovery admission rules. The shared prompt specifies the artifact contract, while the campaign prompt specifies evidence and task constraints; the combined prompt text and runtime code are included in the freeze record. Older jobs, evidence, and experience packages remain in place, and older plans do not automatically bypass code-drift checks.

## Acceptance

CPU contract tests cover non-Posttrain evidence, both instruction-file types, source/target path isolation, redaction, size limits, file digests, and package validation.
Posttrain regressions continue verifying complete per-problem feedback, recovered-evaluation selection, audit exclusion, and independent R1 runs.
Real Docker CPU probes verify network isolation, no GPU allocation, read-only mounts, mock model relay, background-process termination, and artifact freezing.
These checks do not prove experience quality or cross-task score improvements.
