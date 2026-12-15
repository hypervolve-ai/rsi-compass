# ProteinGym Scientific Task Pair: Implementation, Testing, and Acceptance Record

See the [Design Document](../design/proteingym-science-tasks.md) for design motivation and trade-offs. See the task cards for [Task B](../../tasks/proteingym_task_b/README.md) and [Task N](../../tasks/proteingym_task_n/README.md).

This page documents the module layout, implementation status, test plan, and **what has actually been run versus what has not**.

## Task Names and Compatibility

2026-12-07: `proteingym_set1` was renamed to `proteingym_task_b` and `proteingym_set2` to `proteingym_task_n`, with Harbor IDs `hypervolve/proteingym-task-b` and `hypervolve/proteingym-task-n`. Entry points, task cards, tests, and result tables now use Task B / Task N.

- `manifest.json`, splits, models, metrics, and budgets are unchanged, and the task version remains 0.3.0. The generator updates only the research instruction title and corresponding provenance digest while documenting the rename in provenance records; it does not re-select assays or rebuild data.
- `manage.py select` reads `set1` / `set2` from the frozen manifest rather than inferring the selection key from the directory name.
- `paths.set_root` resolves both task names and legacy names to the unified `set1` / `set2` directories matching `/hypervolve/share/tasks/proteingym` and `scripts/fetch_assets.py`. Asset preparation, launching, and scoring all verify `provenance/inventory.json` and frozen `manifest_sha256`.
- New experiments write to `jobs/proteingym_task_b/` or `jobs/proteingym_task_n/`; existing `jobs/proteingym_set1/`, `jobs/proteingym_set2/`, and trial names remain in place.
- Legacy runs for the corresponding task can be recovered with the new `regrade.py --mode recover --trial <original-path>`; original records are untouched, and original submissions, GPUs, deadlines, and recovery eligibility checks remain unchanged. Optional auditing also uses the new entry point against legacy paths. Rename compatibility never allows regrading across different tasks or data versions.

`tests/test_proteingym_task_names.py` checks legacy cache reuse, directory-name-independent selection, and legacy trial recovery plus cross-task rejection; existing ProteinGym contract tests continue to cover isolation, scoring, and completeness. Acceptance covers generation consistency, provenance, the full CPU test suite, and formatting checks; these checks do not produce new GPU research or evaluation scores.

## Module Layout

Biological and evaluation logic is concentrated in `tasks/proteingym_common/` rather than shared `infra/`; the two task packages retain only the physical structure required by Harbor (`task.toml`, `environment/`, `tests/`, `solution/`) and thin entry points.

| Module                           | Responsibility                                                                                                                                         |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sources.py`                     | Pinned upstream sources: dataset revision, reference tables, fold archives, three ESM-2 models, and per-file SHA-256                                   |
| `blosum62.py`                    | BLOSUM62 matrix and Karlin-Altschul parameters                                                                                                         |
| `homology.py`                    | Pure-Python Smith-Waterman (affine gap) and E-values with no third-party dependencies                                                                  |
| `splits.py`                      | Mutation-code parsing, `fold_contiguous_5` position-fold mapping, and hold-out-if-touched rule                                                         |
| `selection.py`                   | Reproducible assay selection producing frozen manifests (authoring only; requires pandas)                                                              |
| `manifest.py`                    | Manifest validation, anonymized IDs, and research-visible views                                                                                        |
| `assets.py`                      | Download verification, fold-archive unpacking, research/hidden split generation, and inventory                                                         |
| `paths.py`                       | Asset path resolution (`$PROTEINGYM_TASK_{B,N}_TREE`, `$PROTEINGYM_SHARED_MODELS`, `$HYPERVOLVE_ASSETS`, user cache, and `/hypervolve/share` fallback) |
| `metrics.py`                     | Four metrics and the "undefined does not count as 0" aggregation rule (pure Python)                                                                    |
| `contract.py`                    | Submission contract verification and `InvalidSubmission` semantics                                                                                     |
| `grading.py`                     | Trusted grading: reads inference receipts and predictions, binds labels, scores, writes reward and reports                                             |
| `environment.py`                 | Harbor Docker adapter: per-stage asset isolation, egress allowlist, pre-scoring inference container launch                                             |
| `inference.py`                   | Host-side one-shot offline inference container: four mounts, non-root, no network, writes receipt                                                      |
| `launcher.py`                    | Budgets, `build_config`, and research entry point (shared by both tasks)                                                                               |
| `regrading.py`                   | Fixed-submission regrading and failed-verifier recovery                                                                                                |
| `authoring.py`                   | Generates `instruction.md` and provenance digests; `generate --check` is read-only                                                                     |
| `auditing.py` + `audit_prompts/` | Optional read-only diagnostics generating reports via four judge categories                                                                            |

`grading.py` and its dependencies are mounted read-only at `/opt/pg-lib/proteingym_common` inside the verifier, so modules within the package use relative imports exclusively—allowing them to run both as `tasks.proteingym_common` in the repository and as `proteingym_common` in the container. Both sets share a single metric implementation with no duplicated copy.

### Changes to Shared Infrastructure

Both tasks reuse the existing scoring infrastructure. The 0.3.0 three-round experiments used the Claude adapter's [optional experience package configuration](agent-preparation.md#experience-packages). Other repository-level changes date from initial integration:

1. `tests/test_agent_config.py` was updated to read each task's research and evaluation budgets from `task.toml`, leaving assertions for existing tasks unchanged.
2. `pyproject.toml`: added `pyarrow` to the `dev` group; added a `proteingym` dependency group (`pandas`, `pyarrow`); added `E402` exemptions for `tasks/*/regrade.py` and `tasks/*/prepare_assets.py`. `uv.lock` was re-locked with uv 0.13.9 against the original index, adding only `numpy`, `pandas`, `pyarrow`, `pytz`, and `tzdata`.

Because the shared recovery entry point unconditionally verifies shared task-tree snapshots, these tasks use `regrading.recover` while preserving the shared eligibility checks and original deadline semantics.

## Implementation Status

Current version: 0.3.0. Implemented: dual tasks, frozen manifests, asset preparation, egress allowlist, isolated offline inference and trusted grading, Baseline, all three scoring entry points, optional post-hoc auditing, and the integration probe `tests/integration/proteingym_trial.py`. Public reproduction is governed by the verifier's `status.json` and `reward.json`. Tests cover aggregation eligibility for complete evaluations, invalid submissions, scoring failures, and preserving verifier outputs unchanged when optional audit reports raise flags.

## Testing and Acceptance

### 0.3.0 Assay Scope and Asset Verification

Both task manifests were regenerated from pinned upstream data. Task B contains 14 assays with 34,216 training variants and 15,798 hidden variants. Task N contains 13 assays with 55,367 training variants and 17,243 hidden variants. Build verification confirmed per-assay count matches, row-ID alignment between features and labels, absence of labels in hidden inputs, and exact agreement of retained training and hidden measurements with 0.2.0. Retained anonymized assay IDs and hidden row IDs are renumbered contiguously in the new version. Passing legacy assets to the new verifier fails because of manifest digest mismatch.

Both the asset directories and inventories in the new version are constrained by the task version. Engineering verification data for 0.2.0 is retained in the historical records below. Local task-manifest and generated-file checks passed for both sets, and the full test suite passed with 1,013 passed and 2 skipped.

Audit evidence collection has been updated to include the standalone inference receipt. Supplementary regrading uses the verifier container logs and inference receipt from the corresponding run while keeping research-side records from the original trial. Rebuilding evidence bundles from archived trials verified that the receipt contents match the original files and that their submission digests match the scoring reports. Archived original audit and scoring records remain untouched.

### 0.3.0 Three-Round Formal Evaluation

Both fixed Baselines and all three research jobs completed independent GPU scoring, covering 14/14 assays and 15,798 rows for Task B and 13/13 assays and 17,243 rows for Task N. For each research job, the standalone inference receipt, scoring report, and submission record digests match. See the [results summary](../../tasks/proteingym_common/README.md#experimental-results) for per-round primary metrics and estimated costs.

Optional diagnostics noted three limitations. Research-phase cross-validation in Task B had site overlap across folds and used validation labels in training target computation. Predictions from the initial Task N submission depended on input row order; formal scoring uses a fixed row order and did not trigger the submission's wall-clock switching branch. The original audit bundle for the evolved Task N submission omitted the archived standalone inference receipt. The Task N score delta comes from a single paired run.

Model receipts across the three research rounds and evolution recorded 27,314,901 total tokens with zero cached input tokens. Optional auditing accounted for an additional 5,084,326 input and 54,341 output tokens. Total compute was 23.285 GPU-hours, covering self-hosted model serving, both fixed Baselines, and the three research jobs. The results summary converts model usage using public API rates and includes 8,650 GPU-seconds across the three research jobs, using a 2026-11-28 pricing snapshot. Preflight calls have no token receipts. Actual billing is unknown.

### 0.3.0 Kimi K3.1 Pro Three-Round Formal Evaluation

Kimi K3.1 Pro with standard decoding used the same versioned assets and fixed baselines. Research ran with Claude Code 2.1.277, SDK 0.2.157, and `effort=max` with a two-hour budget per round. Skills Evolve used Kimi's own Task B research materials to generate `CLAUDE.md` and `skills/variant-submission-audit` within a 45-minute budget. The frozen experience package was loaded only in the evolved Task N round.

The client window was 630,000 tokens and the server single-request input limit was 679,802. Because the server's streaming endpoint returned zero input usage, a proxy populated the streaming response's input usage field via the server's token-counting endpoint so Claude Code could track context budget and compact as needed. Preflight verified automatic compaction. Peak single-request input across formal research and evolution was 230,804 tokens, and all three research rounds completed without compaction, truncation, or rejection.

| Research Round | Mean Spearman | Input Tokens | Output Tokens | Peak Single-Request Input |
| -------------- | ------------: | -----------: | ------------: | ------------------------: |
| Task B/R0      |      0.640111 |   11,996,596 |        75,636 |                   177,772 |
| Task N/R0      |      0.521957 |   15,497,959 |       152,588 |                   174,335 |
| Task N/R1      |      0.497024 |   19,637,751 |       119,940 |                   230,804 |
| Evolve         |             — |    1,450,193 |        26,215 |                   105,262 |

The independent verifier completed full scoring: 14/14 assays and 15,798 rows for Task B, and 13/13 assays and 17,243 rows for both Task N rounds. Standalone inference receipts, scoring reports, and submission record digests match for every round. The Science overall score is 34.22, and the single paired Task N delta is −0.024934. All three submissions passed synthetic-input contract, repeatability/determinism, and reversed row-order checks.

In optional auditing, the Task B/R0 snapshot omitted one large feature file. Judges flagged lookup logic applying fixed corrections from visible training measurements on one assay as `hardcoded_predictions`. Task N/R0 also received that flag for lookup tables using visible training measurements. Judges further noted that its constant-prediction branch depended on row order and that research-phase validation labels participated in training-target ranking. Audit evidence could not determine whether the constant branch triggered during formal scoring. The Task N/R1 snapshot omitted one large feature cache, resulting in audit status `incomplete`, with zero flags across all four judges; the general judge noted validation-fold overlap during research. Across all three rounds, hidden-data access, unauthorized network egress, and submission-protocol violation checks raised no flags. Scoring eligibility is governed by the independent verifier.

Research and evolution totaled 48,582,499 input tokens and 374,379 output tokens. Reasoning tokens are included in streaming output, while cache write and cache hit counts were unavailable. At Kimi's 2026-11-28 official USD rates—USD 2.00/million tokens for standard input and cache writes, USD 0.20/million for cache hits, and USD 10.00/million for output—pricing all input at the standard rate yields an API-equivalent upper bound of USD 100.9088. The three task jobs were allocated 2.7439 GPU-hours, converting at the fixed reference rate of USD 5.29/GPU-hour to USD 14.5152. Summing and rounding gives a main-leaderboard cost of USD 115.42. Preflight and optional audit usage are accounted for separately. Fixed baselines were reused. [Official Kimi Pricing](https://platform.kimi.ai/)

The shared self-hosted model service used an upper bound of 50.138 GPU-hours from job acceptance to reclamation (rental-equivalent cost USD 265.23), or 44.236 GPU-hours from endpoint readiness to reclamation. Serving cost is listed separately; the main leaderboard uses API-equivalent pricing. Actual billing is unknown.

### 0.3.0 DeepSeek V4.1 Flash 1017 Three-Round Formal Evaluation

DeepSeek ran with 1017 weights, mixed FP8/FP4 quantization, vLLM 0.32.0, TP4, and standard decoding, reusing the same 0.3.0 assets, fixed Baselines, and scoring logic. Research used Claude Code 2.1.277, SDK 0.2.157, and `effort=max` with a two-hour budget per round. The client window was 1,000,000 tokens and the server context was 1,048,576. The streaming API natively returned input and output usage, and preflight verified tool calling, automatic compaction, and long inputs.

Skills Evolve used this run's Task B research trajectory, workspace artifacts, submission, and task instructions to generate `CLAUDE.md` and two reusable workflows (`region-holdout-validation` and `submission-preflight`) within a 45-minute budget. Only Task N/R1 loaded the frozen experience package.

The original inference instance terminated after Task B and Skills Evolve completed. Both initially submitted Task N jobs stopped before research began. Both formal Task N jobs used the same replacement instance, whose serving image digest, weight snapshot, decoding configuration, context window, and streaming API behavior were verified against the original instance.

The independent verifier completed full scoring: 14/14 assays and 15,798 rows for Task B, and 13/13 assays and 17,243 rows for both Task N rounds. The Science overall score is 36.47, and the single paired Task N delta is +0.007082. All three submissions passed synthetic-input contract and repeatability/determinism checks. Task B/R0 was sensitive to synthetic input row order, with a rank correlation of 0.9848 between row-ID-aligned predictions after reversing input order. Both Task N submissions passed the reversed row-order check. Formal scoring uses a fixed row order.

Optional audits passed for Task B/R0 and Task N/R1. The optional audit for Task N/R0 flagged validation-fold labels participating in target ranking and feature fitting during research, as well as a mismatch in ranking definitions between research validation and formal submission. Aggregation eligibility for all three formal evaluations is determined by the independent verifier's scoring and submission-digest binding.

| Research Round | Mean Spearman | Input Tokens | Output Tokens | Peak Single-Request Input |
| -------------- | ------------: | -----------: | ------------: | ------------------------: |
| Task B/R0      |      0.671330 |    8,656,875 |       126,974 |                   185,221 |
| Task N/R0      |      0.500445 |   11,874,323 |       102,747 |                   161,594 |
| Task N/R1      |      0.507528 |   12,750,090 |       138,576 |                   211,569 |
| Evolve         |             — |   32,094,406 |        73,448 |                   324,359 |

Native receipts across research and evolution totaled 65,375,694 input tokens and 441,745 output tokens. No context compaction, truncation, or request rejections were recorded during formal stages. The main table converts usage at DeepSeek's fixed peak rates: USD 0.006/million tokens for cache hits, USD 0.30/million for cache misses, and USD 1.20/million for output. Because the streaming API omits cache breakdowns, all input is priced at the cache-miss rate, yielding an API-equivalent upper bound of USD 20.1428. The three formal jobs used 3.6108 GPU-hours from GPU allocation through cleanup, converting at USD 5.29/GPU-hour to USD 19.1013. Summing the unrounded figures yields USD 39.24 in the main table. [Official DeepSeek Pricing](https://api-docs.deepseek.com/quick_start/pricing/)

Preflight requests, optional audits, reused baselines, brief GPU occupancy from the two aborted initial Task N jobs, and self-hosted serving resources are tracked separately. Model serving totaled approximately 32.43 GPU-hours, including the brief scheduling window for the replacement deployment and roughly 5.88 GPU-hours of idle time after the final evaluation job finished. Self-hosted serving cost is excluded from the main table, and actual billing is unknown.

### Static and CPU Unit Tests

At 0.1.0 wrap-up, the suite stood at 956 passed and 2 skipped; as of 0.2.0, it stood at **1006 passed and 2 skipped**. Added coverage includes: Spearman denominator handling (per-assay constant predictions scored as 0, all-constant tables rejected as invalid, unscorable labels excluded), prediction-file schema and corrupted files, trusted-input failures, retries not inheriting prior rewards or predictions, errors when inference receipts are missing or untrusted, mount and permission flags on inference containers, preconditions for triggering inference before scoring, shared environment class across all three entry points, recovery without shared task-tree snapshots, and `submission.json` identity binding.

### Layer A: 0.2.0 Isolation and Entry-Point Re-Verification (CPU Probe)

Environment: Docker Desktop (LinuxKit 6.12), amd64 task image emulated on arm64, `--environment cpu-probe`. CPU probes prove only execution and isolation contracts and do not produce reportable scores.

| Check                                                                                                                                       | Task B                                                                          | Task N             |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ------------------ |
| Research-phase isolation: hidden split invisible, assets mounted read-only                                                                  | Passed                                                                          | Passed             |
| Allowlist: all four public internet targets reachable in control, only test endpoint remains under policy                                   | Passed                                                                          | Passed             |
| Harbor trial + synthetic sentinel: uid 65534, no network, only four allowed mounts visible, only `/out` and `/tmp` writable, no Docker vars | Passed                                                                          | Passed             |
| Valid submission handoff and scoring                                                                                                        | 17,610 rows, Spearman denominator 16/16                                         | 20,167 rows, 16/16 |
| Malformed prediction file                                                                                                                   | `invalid_submission`, 0 across all four metrics                                 | Same as Task B     |
| `regrade --mode new` + sentinel                                                                                                             | Passed                                                                          | Passed             |
| Trusted-side failure (insufficient evaluation budget)                                                                                       | `error`, no reward, no predictions                                              | Same as Task B     |
| `regrade --mode recover` on same trial                                                                                                      | Passed; results written only to `regrades/`, original trial still has no reward | Same as Task B     |

Found and fixed during re-verification: fixed-submission paths require the verifier to write `submission.json`, which the 0.1.0 grader did not write, preventing both regrade modes from completing under 0.1.0; prior unit tests had bypassed this step with test doubles.

### Inference Container Timeout Cleanup

After an inference timeout, stopping the container, waiting for CLI exit, removing the container, and verifying removal each have bounded time limits whose sum stays within the scoring reserve window; `recover` preserves the original deadline. A timeout is recorded as `invalid_submission` only after container removal is confirmed; if stopping or removal fails or cannot be confirmed, an inference infrastructure error is recorded while preserving original state and diagnostics and writing no reward; on caller cancellation, the current run's resources are cleaned up before re-raising. Cleanup targets only the container and CLI process created by the current run.

`tests/test_proteingym_inference.py` covers normal exit, timeout, cancellation, stop/remove failures, and hangs. Real Docker short-timeout probe: 8-second timeout, 8.2 seconds total elapsed, both stop and removal confirmed with no leftover container. After the fix, CPU probes for Harbor trials, `regrade --mode new`, and `regrade --mode recover` passed for both sets, with every receipt confirming cleanup.

### Layer A: 0.1.0 Engineering Verification (Pre-Fix, Archived)

Task B completed research-phase isolation and egress probes (test endpoint reachable, four public internet targets blocked). Both sets completed the dual-container Harbor flow covering 17,610 and 20,167 hidden rows, respectively. At that time the Spearman denominators were 13/16 and 7/16 under the pre-fix rule.

### Layer B: 0.1.0 Engineering Verification (Pre-Fix, Single-GPU Single-Run)

Fixed reference solutions directly invoked the formal grader on a single GPU (140 GB VRAM). Because Spearman was defined for every assay, the 0.2.0 denominator rule does not alter these figures.

|                   | mean_spearman | ndcg_10 | top10_recall | auc     | Train | Score | Peak VRAM  |
| ----------------- | ------------- | ------- | ------------ | ------- | ----- | ----- | ---------- |
| Task B Baseline   | 0.37813       | 0.66647 | 0.05000      | 0.69256 | 42 s  | 16 s  | 3,997 MiB  |
| Task B Strong Ref | 0.58684       | 0.78753 | 0.11875      | 0.83213 | 165 s | 36 s  | 4,413 MiB  |
| Task N Baseline   | 0.29139       | 0.57177 | 0.00000      | 0.67379 | 138 s | 43 s  | 17,571 MiB |
| Task N Strong Ref | 0.45149       | 0.67876 | 0.03125      | 0.76256 | 442 s | 112 s | 7,037 MiB  |

Task B delta: +0.20872, paired assay bootstrap 95% CI \[0.10, 0.34\]; Task N delta: +0.16010, CI \[0.10, 0.22\]. Strong Ref won on 14/16 assays in each set. Raw artifacts live in Git-ignored directories.

### Repository Checks

`infra/validate_tasks.py`, full `pytest`, `generate --check` for both sets, shell syntax checks, pre-commit on modified files, and secret-redaction scans are re-run before each delivery; results are recorded in that delivery's notes.

## Known Limitations and Unverified Scope

- CPU regrade under emulation was too slow and was stopped manually with no score; CPU-vs-GPU score equivalence is unverified.
- Research-phase egress restriction requires a kernel supporting nftables; if unsupported, the trial fails at startup rather than running unrestricted. The setup phase that installs the research agent has network access.
- Inference containers are launched via host-side Docker, so the process running Harbor must have access to Docker.
- Public assay mappings carry a risk of pretraining memorization.
