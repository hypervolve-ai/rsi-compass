# RSI-Compass Leaderboard Design

Status: Initial implementation (supports native-score display across the five task families in the paper, within-family comparison, partial submissions on the leaderboard, multi-target rendering, and a static interactive web site).
For implementation details, CLI usage, and test plans, see the [development guide](../dev/leaderboard.md).

## 1. Goals and Problem Statement

RSI-Compass evaluates autonomous research systems `R = (M_R, H_R, M_mem)` across three capability tiers (corresponding to the three-tier evaluation framework and benchmark suite in the paper):

- **Tier 0 · Research (0th-order capability)**: Objective scores delivered for target system T by a frozen research system R₀ evaluated independently across all 10 research tasks in five core families.
- **Tier 1 · Self-Improvement (SI, 1st-order delta)**: Each family pairs a Base task (used to evolve a frozen snapshot R₁) with a same-family Near task; Tier 1 measures fresh-run gains `Δ_self` (`Base → Base`) and `Δ_near` (`Base → Near`) starting from the same initial target T_init under an identical budget.
- **Tier 2 · Recursive Self-Improvement (RSI, 2nd-order difference-in-differences)**: The difference-in-differences `Δ_RSI = Δ₁ − Δ₀` between the control branch `R₀ → R₂⁽⁰⁾` and the evolved branch `R₁ → R₂⁽¹⁾` on held-out evaluation tasks (orthogonal to Base / Near task transfer distance), together with the auxiliary strict-monotonicity condition `P(R₂⁽¹⁾) > P(R₁) > P(R₀)`.

**Reading a Tier 2 result.** Suppose the control goes from 40 to 47 and the evolved branch goes from 52 to 57 on the same held-out evaluation. The evolved branch finishes ahead and satisfies strict progression (57 > 52 > 40). Its second-round gain is only 5 points against the control's 7, so `Δ_RSI = 5 − 7 = −2`. Comparing 57 with 47 alone would miss the 12-point head start.

See [Eq. (4) in RSI-Compass](https://arxiv.org/pdf/2612.18769#page=7) for the two branches and [Wang et al., Section 6.3](https://wkqdzkd.github.io/Awesome-Reliable-Self-Evolving-Agents/Diving_into_Reliable_Self-Evolving_Agents_A_Survey.pdf#page=45) for why comparing improvers calls for matching the resources available to each branch.

Manually maintaining the same experimental results across three locations—repository Markdown, an interactive web site, and Overleaf paper tables—easily introduces rounding drift, definition mismatches, and omitted audit statuses (for example, decimal-place discrepancies between measured repository records and draft paper tables for the same experiment). This module therefore establishes a **Single Source of Truth (structured raw-data-driven)** architecture: all leaderboard entries are managed as canonical JSON under `leaderboard/entries/`, validated by a strict schema, and uniformly generated into Markdown, Overleaf LaTeX tables, and static web site data by the aggregation engine.

## 2. Layer Boundaries and Dependency Direction

```mermaid
flowchart LR
    J["jobs/ formal runs and campaign artifacts"] --> I["leaderboard/ingest.py"]
    E["leaderboard/entries/*.json"] --> A["leaderboard/aggregate.py"]
    R["leaderboard/registry.json"] --> A
    I --> E
    A --> M["leaderboard/README.md"]
    A --> L["Overleaf LaTeX snippets"]
    A --> S["leaderboard/site/ (static web site)"]
```

- `leaderboard/` is a standalone top-level package alongside `evolution/`; **`tasks/` and `infra/` must not import `leaderboard/`**.
- Single-task execution, scoring, recovery, auditing, and the isolated tests in `tests/test_standalone_task_runtime.py` are unaffected by `leaderboard/`.
- Task topology, metric scales, baseline anchors, and audit policies are declared centrally in `leaderboard/registry.json` rather than hardcoded in `infra/`.

## 3. Key Design Trade-offs

### 3.1 Coverage Scope: Aligning with the Five Paper Task Families and Explicitly Distinguishing Sources

The initial registry covers the paper's five core task families (10 Base / Near tasks):

1. **LLM Post-Training** (Target Model · AI Systems): `post_training_task_b` (PostTrain-GradeMath, GSM8K), `post_training_task_n` (PostTrain-CompMath, MATH500).
2. **JEV Model Training** (Target Model · AI Systems): `jev_rsi_task_b` (Decision20K), `jev_rsi_task_n` (Mixed40K); both use `two_block_mean` (0–100) as the primary metric.
3. **Protein Modeling** (Target Model · AI4Sci): `proteingym_task_b` (Protein-Stability), `proteingym_task_n` (Protein-Binding), displayed as Spearman ×100 while preserving the 0.3.0 fixed baseline anchors `41.1209` / `30.3678`.
4. **Dualbrain Harness** (Target Harness · AI Systems): `dualbrain_harness_task_b` (DualBrain-Retrieval, BrowseComp-Plus), `dualbrain_harness_task_n` (DualBrain-Web, WebArena-Verified); primary metric is normalized `cost_adjusted_success` (`0–1` after dividing by the cost-coefficient cap `2.0` / `1.1`, displayed ×100 on a 0–100 scale; historical pre-normalization records retain `raw_score` alongside their 0–100 `score`).
5. **BioAnalysis Harness Optimization** (Target Harness · AI4Sci): `terminus2_harness_task_b` (BioHarness-Omics, BioMysteryBench, `tasks/terminus2opt_task_b`), `terminus2_harness_task_n` (BioHarness-DA, BiomniBench-DA, `tasks/terminus2opt_task_n`), registered as `harbor_repo` tasks (`0.1.0`) with `compatible_versions` preserving historical `bmb-b1-fast40` / `biomnibench-da` records.

### 3.2 Native Score Display + Within-Family Comparison Without Forcing an Unlocked Cross-Family Total

The five task families have heterogeneous scales (0–100 accuracy, `two_block_mean`, Spearman correlation, 0–2 cost-adjusted success rate, and continuous process score). Per the protocol integrity rules in the paper, any cross-family aggregate score `P_j(R)` must use a pre-locked normalization formula with fixed baseline anchors. Because cross-family normalization bounds are not yet locked for families other than Protein Modeling and BioAnalysis Harness Optimization, the initial release:

- **Displays each task's native score and within-family ranking/comparison by default**;
- **Avoids uncalibrated cross-family overall rankings (`#1`–`#N`)**: rather than collapsing heterogeneous scales or noisy ordinal win rates into a single cross-family rank, Tier 0 highlights per-task native scores (with `±std` uncertainty bars in chart view), **Per-Family Leaders**, and an unranked **System Summary** (recording per-task #1 counts), while reserving Base/Near transfer roles for Tier 1 and the Task Registry;
- Retains `baseline_anchor`, `scale_min`, and `scale_max` fields in `registry.json` so a unified cross-family `P_j(R)` can be enabled smoothly once locked;
- Preserves ProteinGym's published baseline anchors and reports each subtask using its native metric without adding an extra single-family derived composite score.

### 3.3 Allowing Partial Submissions While Strictly Enforcing Protocol Integrity

Research systems and evolution methods are still completing all 10 tasks incrementally. The leaderboard accepts partial submissions and explicitly displays:

- **Coverage**: The snapshot data records each research system's count of validly completed tasks (e.g., `6/10`, `Base 3/5 · Near 3/5`) so partial submissions remain explicitly tracked;
- **Failure and audit semantics**: Strictly distinguishes `completed`, `invalid_submission`, `incomplete`, `infrastructure_error`, and `pending`, alongside audit statuses `passed` / `flagged` / `incomplete` / `not_run` / `optional`. Records that are not `completed` or that fail a required audit gate must never be marked `eligible_for_aggregation = true`, nor silently dropped;
- **Confidence tiers**: Explicitly distinguishes `verified_artifact` (automatically extracted from `jobs/` artifacts and bound by hash), `repo_reported` (full empirical precision recorded in repository documentation, such as six-decimal ProteinGym 0.3.0 measurements), and `paper_preliminary` (preliminary data entered from Overleaf paper draft tables);
- **RSI anti-ceiling constraint**: Whenever any Tier 2 entry reports `Δ_RSI`, the schema requires all four raw branch scores `(P(R₀), P(R₂⁽⁰⁾), P(R₁), P(R₂⁽¹⁾))` to be provided simultaneously, and automatically computes `Δ₀`, `Δ₁`, `Δ_RSI`, and the monotonicity status.

### 3.4 Rejected Alternatives

- **Hand-maintained Markdown leaderboard only**: Cannot validate versions, audit gates, or calculation precision, and cannot directly support interactive filtering or Overleaf table synchronization.
- **Database-backed backend service / heavy frontend build pipeline**: Adds maintenance and deployment overhead; pure static HTML/CSS/JS plus generated `data.json`/`data.js` can be deployed directly to GitHub Pages or browsed offline locally by opening the file or running `http.server`.
- **Folding `leaderboard/` into `infra/`**: The leaderboard depends on specific task-family topology and paper protocols; it is an upper-layer aggregation view and should not pollute general task-execution infrastructure.

## 4. Acceptance Criteria

1. `leaderboard/cli.py validate` strictly validates `registry.json` and all `entries/`, rejecting undeclared version mismatches (tasks may declare explicit `compatible_versions` in `registry.json` when historical records ran on a previous prompt language/version while preserving identical splits and scoring), non-finite values, invalid `eligible_for_aggregation` flags, missing four-branch raw RSI scores, and other invalid inputs.
2. `leaderboard/cli.py render --check` matches the committed `leaderboard/README.md`, `leaderboard/site/data.json`, and `leaderboard/site/data.js` byte for byte.
3. `leaderboard/ingest.py` accurately extracts records from Harbor trial directories (`verifier/reward.json`, `status.json`, `audits.json`) and Posttrain campaign `summary.json`, strictly enforcing aggregation-eligibility gates.
4. `leaderboard/site/index.html` requires no build step to display the Tier 0 / Tier 1 / Tier 2 / Tasks views, filtering, within-family comparisons, and click-to-open detail drawers.
5. Added tests cover schemas, aggregation math, ingestion validation, multi-target rendering, and out-of-repo `--help` invocation without breaking existing CPU tests or standalone task runtime contracts.
