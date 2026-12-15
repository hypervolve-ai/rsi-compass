# ProteinGym Scientific Task Pair: Design and Trade-offs

Status: `tasks/proteingym_task_b` and `tasks/proteingym_task_n` are implemented according to this design, currently at version 0.3.0 (see the version history at the end of this document).
For implementation details, test plans, and empirical records, see the [development log](../dev/proteingym-science-tasks.md).

## Task Naming and Data Identity

The public names are standardized as **ProteinGym Task B** (formerly Set 1, stability and expression) and **ProteinGym Task N** (formerly Set 2, binding and enzymatic activity), corresponding to task packages `tasks/proteingym_task_b/` and `tasks/proteingym_task_n/`.
This rename changes only names, entry points, and instruction titles while keeping version 0.3.0; data, models, budgets, and scoring protocols are unchanged, so historical scores remain directly comparable.

The `set1` / `set2` fields and file bytes in the frozen manifests remain unchanged: they denote data identity and are no longer inferred from task directory names.
Asset caches continue to use `proteingym_set1/<version>/` and `proteingym_set2/<version>/`, preserving version and manifest digest verification. New experiments use `jobs/` subdirectories under the new task names; existing experiments and caches are not migrated.
The new entry points accept only this task's legacy trial identity when recovering failed evaluations, still preserving the original submission, GPU, and deadline; cross-task recovery is disallowed, and legacy Python import shims are not provided. See the [development guide](../dev/proteingym-science-tasks.md#task-names-and-compatibility) for implementation and acceptance details.

## Problem Statement

The existing six tasks all optimize either "model post-training" or "harness orchestration." They cannot answer whether an RSI system can **autonomously perform scientific modeling**: selecting its own features, choosing representations, designing models and ensembles, and being objectively evaluated on a sequence segment it has never seen.

This task pair provides that dimension while meeting the baseline requirements of an open-source benchmark: publicly reproducible, protocol-clean, physically network-isolated during the research phase, physically isolated in an independent verifier, and free of internal dependencies.

## Why ProteinGym DMS Substitutions

| Candidate                                           | Why Not Adopted                                                                                                                   |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| Molecular property prediction (QM9, MoleculeNet)    | Severe data leakage; public splits and leaderboards have been repeatedly memorized, allowing recall                               |
| Protein structure prediction                        | Evaluation relies on large structural toolchains and CASP-style manual workflows; 2 hours on 1 GPU cannot close an effective loop |
| Newly collected internal scientific data            | Cannot be open-sourced, violating the "100% self-contained and publicly reproducible" requirement                                 |
| ProteinGym zero-shot (unsupervised variant effects) | Little room for "research": answers reduce largely to picking a pretrained model, not autonomous modeling                         |
| **ProteinGym DMS substitutions supervised splits**  | **Adopted**                                                                                                                       |

Rationale for adoption:

1. **MIT-licensed, ungated, and pinnable by revision.** The data, fold splits, and three protein language models are all public.
2. **Genuine modeling space.** The visible training set provides tens of thousands of labeled measurements, requiring the research system to make real trade-offs among features, representations, fine-tuning strategies, losses, and ensembles rather than tuning a single hyperparameter.
3. **Objective and programmatically verifiable.** Scoring only aligns predictions with held-out measurements to compute ranking metrics, requiring no judge model.
4. **Enables true extrapolation.** The official `fold_contiguous_5` partitions mutation sites into contiguous segments; holding out an entire segment forces the model to extrapolate to an unseen protein region rather than interpolating over already-seen sites.

## Cross-Set Partitioning: Two Independent Mechanistic Halves

`Set1 = Stability + Expression`, `Set2 = Binding + Activity`. These two readout groups depend on different parts of a protein (global folding stability and abundance vs. interface binding and catalytic sites), so transferring a method tuned on Set1 to Set2 is not the same problem.

To keep the two sets genuinely independent, selection rules run in a fixed order (`tasks/proteingym_common/selection.py`):

1. Candidate pool: belongs to the set's mechanisms, wild-type length ≤ 1000, total measurements ≥ 1000, and hidden split ≤ 6000 rows.
2. **Cross-mechanism protein exclusion**: Any protein measured under both mechanism groups anywhere in ProteinGym (10 proteins) is excluded from both sets, preventing the same protein from appearing across sets under different readouts.
3. Round-robin supply by mechanism, with each mechanism's queue sorted descending by `(contains multi-mutant combinations, hidden split size)`. This prioritizes multi-mutant extrapolation while preventing a single large assay from exhausting the sample budget.
4. **Homology filtering**: Local Smith-Waterman alignment (BLOSUM62, gap open 11 / extend 1) against the wild-type sequence of every already-selected assay across **both sets**; candidates with Karlin-Altschul E-value ≤ 0.01 are rejected.
5. Total hidden sample cap per set is 30,000; `set2` (whose Binding/Activity pool is tighter) is solved first, followed by `set1`.
6. **Assay scope filtering**: Versioned exclusions are applied to the selected list, leaving vacated slots empty. The filtering rationale and exclusions are recorded in both manifests' `scope`. Retained assays keep their original contiguous folds and scoring rules.

Result: Task B contains 14 assays and 15,798 hidden variants, and Task N contains 13 assays and 17,243 hidden variants; the two sets have zero protein overlap, and the tightest surviving homology pair has E = 1.1e-2, above the threshold.

### Why E-Value Instead of Percent Sequence Identity

Thresholds like "sequence identity \< 30%" are unreliable for short sequences: two unrelated 40-residue domains can easily align locally above 30% identity, while genuine remote homologs may have only 25% identity yet share a fold. E-value accounts for both alignment score and sequence length, making it more stable across the 37–805 residue span in these tasks. The 0.01 threshold is roughly three orders of magnitude stricter than BLAST's default of 10.

Homology computation is implemented in **pure Python with no third-party dependencies** (`homology.py`), because the frozen manifests record the E-value of every accepted pair and repository tests must recompute those numbers without installing external alignment tools. The implementation was verified pair-by-pair against Biopython's `PairwiseAligner` (local, BLOSUM62, open -11, extend -1).

## Within-Task Holdout: Contiguous Segments + Touch-to-Holdout Rule for Multi-Mutants

Which fold is held out is determined by `sha256("hypervolve-proteingym-v1:" + DMS_id) % 5`. The benefit of a fixed salt is that fold selection can be independently recomputed from the manifest rather than cherry-picked per assay (which would introduce difficulty bias).

The official multiples tables provide only `fold_rand_multiples` and **no contiguous fold**. This task extends the scheme as follows:

> A mutant belongs to the hidden set if **any** of its mutated positions falls within the held-out segment.

That is, "touch-to-holdout": once a combinatorial mutant touches the held-out segment, it is completely invisible during research with no partial leakage. This is this task's extension to the official scheme rather than an upstream definition, and both the README and manifests state it explicitly. If a position appears only in multi-mutant rows (unlabeled in the official single-mutant table), it takes the fold of the nearest labeled position—breaking ties toward the smaller position—to preserve segment contiguity.

A side effect is two extreme cases: `set1/assay_13` and `set2/assay_05` have hidden splits larger than their visible splits because the vast majority of their combinations touch the held-out segment. Both are intentionally retained as the hardest extrapolation assays in each set.

## Anonymization and the True Boundary of "Public Reproducibility"

During research, only consecutive anonymized IDs are visible. Numbering is determined by sorting `sha256(salt#DMS_id)`, so indices are uncorrelated with name, size, or mechanism—numbering by name or scale would directly leak those attributes. No upstream assay names, UniProt IDs, gene names, or source filenames exist inside the research container.

**However, set composition is public**: `manifest.json` contains the full mapping, without which the task would not be reproducible. Real protection comes from runtime boundaries rather than secrecy of the mapping: the research container cannot read this repository, cannot read hidden labels, and has no network access beyond the model endpoint. A system that has already memorized ProteinGym could in principle recognize a protein from its wild-type sequence; optional post-run auditing can check whether memorized label values were used. This is the task's **primary contamination risk**, and both the README and audit prompts disclose it candidly rather than claiming anonymization equals contamination prevention.

## Research-Phase Network Isolation: Using Harbor's Native Allowlist Directly

The requirement is that "the research container physically cannot reach the public internet, with only `AGENT_BASE_URL` reachable." Harbor 0.26.0 already includes this mechanism: `network_mode = "allowlist"` launches an egress-control sidecar whose network namespace is shared by the research container; the sidecar blocks all outbound traffic by default via netfilter, permits only configured hosts, and forwards requests through a minimal single-target forwarding proxy. Harbor's trial orchestration also automatically adds the selected agent's inference endpoint host to that allowlist.

Therefore **no parallel custom proxy was built**: reimplementing it would only add another attack surface to maintain and audit, while forfeiting Harbor's per-phase switching (`public` during setup, `allowlist` during research).

The repository's shared `infra/task_environment.py` intentionally supports only `public` and `no-network`. To avoid touching the other six tasks, relaxation is confined to this task family's own subclass `tasks/proteingym_common/environment.py:ProteinGymEnvironment`:

- `_requires_egress_control` enables the sidecar only when an `allowlist` phase is present; `no-network` continues to use Compose `network_mode: none`, which **physically has no network interface** and is stronger than rule-based filtering.
- `validate_network_policy_support` accepts `allowlist` and delegates to Harbor's own validation while preserving the shared adapter's existing behavior for `public`/`no-network`.
- Regression tests also assert that the shared adapter still rejects `allowlist` (leaving the other six tasks unchanged).

The setup phase is declared `public` because the caller's research agent CLI needs network access to install; this window precedes the start of the research budget, and the README explicitly documents it as the sole open window.

## Evaluation Contract and Failure Semantics

The research system delivers an **executable inference entry point**, not a predictions file:

```bash
python3 /app/output/predict.py --input <hidden_inputs.parquet> --output <predictions.parquet>
```

This keeps the hidden set permanently out of the research container and ensures submissions are genuinely models that can run on new inputs. The verifier runs in a separate container (`environment_mode = "separate"`, `network_mode = "no-network"`) with collected `/app/output` and the hidden split mounted read-only.

Failure semantics are strictly three-way, rejecting any "swallowing errors to produce a reward":

| Status               | Meaning                                                                                                                                             | Reward                    |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| `completed`          | Every hidden sample has a prediction, and all four metrics are computed over their respective denominators                                          | Actual scores             |
| `invalid_submission` | Submission violates contract (missing entry point, escaping symlink, non-zero exit, timeout, row count/ID mismatch, NaN/Inf, constant degeneration) | All four 0.0, with reason |
| `error`              | Verifier itself cannot execute the protocol (missing inputs, insufficient budget)                                                                   | **No reward written**     |

Partial evaluations are never scored. `reward.json` holds only the four numeric values; per-assay breakdowns, each metric's denominator, artifact sha256, elapsed time, and diagnostics go into a separate `evaluation_report.json`, adhering to the repository constraint that Harbor's reward remain a flat numeric map.

### Metric Selection

Primary metric `mean_spearman`: computed per assay, then averaged with equal weight across assays. Per-assay computation is mandatory—different assays have completely different `DMS_score` scales, and pooling would let large assays dominate the result. Equal weighting gives small and large assays identical weight, which is a deliberate trade-off (documented as a limitation in the README).

The other three metrics address distinct downstream uses: `mean_ndcg_10` and `mean_top10_recall` measure whether the best variants are ranked at the top (the real use case in protein engineering), while `mean_auc` connects to the binary labels provided upstream.

**Undefined metrics are not scored as 0**: when an assay's held-out labels are constant, or its binary labels have only one class, that metric is undefined for that assay and is excluded from the mean (with the denominator recorded) rather than treated as 0. Conflating "unmeasurable" with "measured poorly" systematically depresses all methods' scores and masks task defects.

**The primary metric's denominator is determined solely by labels**: when labels are rankable but a submission outputs constant predictions on that assay, that assay's Spearman score is recorded as 0.0 and kept in the denominator. Excluding it instead would let a submission inflate its mean by collapsing its worst assays to constants. Submissions that are constant across the entire table are still marked `invalid_submission`. The other three metrics retain their original definitions and report their actual denominators.

## Submission Execution and Hidden-Label Isolation

The verifier container holds hidden labels, private assay metadata, scoring code, and scoring reports, so submission code does not run inside it. Harbor 0.26.0's verifier (both formal trials and the fixed-submission path in `infra.evaluation`) runs the test script via `environment.exec(command=…/tests/test.sh…, env=…)`. Before that call, `ProteinGymEnvironment.exec` launches a one-shot inference container from the host side using the same verifier image (`inference.py`):

- `--network none`, non-root user, read-only root filesystem, `--cap-drop ALL`, `no-new-privileges`;
- Only four mounts: unlabeled inputs, read-only models, read-only submission snapshot, and a per-run writable predictions directory;
- Does not mount the Docker socket, research workspace, labels, assay metadata, scoring code, or report directory;
- The GPU version uses only the verifier's own single GPU, while CPU probes allocate no GPU; on timeout, only the container created for this invocation is cleaned up.

After inference completes, the host writes a receipt (status, exit code, elapsed time, and submission digest), which the verifier mounts read-only. The scoring process reads only the receipt and predictions file, retaining existing file-validation and scoring rules. A missing receipt, inference-infrastructure failure, or mismatch between the receipt's submission digest and the scored artifact is recorded as `error`, **with no fallback to executing inside the verifier container**. Submission-side problems (non-zero exit, timeout, missing or malformed predictions file) are recorded as `invalid_submission`.

Formal trials, `regrade --mode new`, and `regrade --mode recover` all score via the same environment class and verifier definition. The shared recovery entry point additionally checks shared task-tree snapshots, which this task does not have, so recovery uses a task-owned implementation: it keeps the shared eligibility checks, original absolute deadline, and `regrades/` output location, omitting only the shared task-tree snapshot step.

Dropping privileges alone is insufficient to prove isolation. Acceptance is anchored by synthetic sentinels on both sets: the sentinel reports visible mounts, readable/writable paths, network state, and uid from inside the inference container and outputs only that metadata.

### Rejected Isolation Approaches

- **Dropping privileges inside the verifier**: Visibility depends on host file permissions and cannot guarantee that labels, scoring code, and reports are unreachable.
- **Creating a new mount namespace inside the verifier**: Requires additional Linux capabilities, weakening the verifier's own confinement.

## Preinstalled Open-Source Assets and Baseline Anchor

The research image is based on the public `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (digest-pinned), adds a version-locked scientific stack, and mounts three MIT-licensed protein language models (35M / 150M / 650M) read-only. Providing all three sizes makes "what model size to use and whether to fine-tune" a real budget decision for the research system.

The baseline (`solution/solve.sh`) is fixed to frozen `esm2_t12_35M_UR50D` mean pooling + per-assay Ridge regression. It intentionally **avoids** wild-type contrasting, mutation-site/substitution-identity features, larger models, and fine-tuning, leaving clear headroom for improvement while completing in a few minutes to serve as an `--agent oracle` pipeline check. No strong reference implementation is placed in the task starter.

## Asset Distribution: Read-Only Asset Tree Outside the Repository

Raw measurements, fold splits, and model weights are excluded from Git. `scripts/fetch_assets.py --tasks proteingym` (from `hypervolve-ai/rsi-compass-assets`), `prepare_assets.py` (from pinned upstream URLs), and the shared cluster tree `/hypervolve/share/tasks/proteingym` all share one unified layout:

```
<root>/downloads/                       Upstream raw files (prepare_assets.py only; never mounted)
<root>/models/<model>/                  Three protein language models; read-only in both phases
<root>/set{1,2}/assets/research/        Visible training split + anonymized assay metadata
<root>/set{1,2}/assets/hidden/          Hidden features and labels; mounted only in the verifier
<root>/set{1,2}/assets/inputs/          Label-free hidden inputs (mirrors assets/hidden/)
<root>/set{1,2}/provenance/inventory.json  Frozen manifest and sha256 digests of generated files
```

Read paths honor per-target overrides (`$PROTEINGYM_TASK_B_TREE`, `$PROTEINGYM_TASK_N_TREE`, `$PROTEINGYM_SHARED_MODELS`), then a populated per-user cache at `~/.cache/rsi-compass/assets/tasks/proteingym` (or `$HYPERVOLVE_ASSETS/tasks/proteingym`), then `/hypervolve/share/tasks/proteingym` when present on a shared cluster. Write paths (`prepare_assets.py`) always default to the writable per-user cache and refuse to mutate the shared tree. Keeping assets outside the checkout physically guarantees hidden labels cannot enter any Docker build context. Before starting a trial, the environment adapter verifies `provenance/inventory.json`, the frozen `manifest_sha256` used by the task, and every model digest.

Inside the container, `prepare.py` also asserts the inverse: the research container must not see `hidden/`, the verifier must not see `research/`, and real write probes confirm both asset mounts are read-only (under root, `os.access(W_OK)` falsely reports read-only bind mounts as writable).

## Scoring Results and Optional Audit

Public reproduction requires only preparing the frozen assets, running the research agent, and completing independent scoring. Use the verifier's `reward.json`, `status.json`, and `evaluation_report.json` to report metrics, status, denominators, and submission digest. Submissions completing full scoring are marked `eligible_for_aggregation=true` in `status.json`. Older archives can be verified via `evaluation_status=completed`, complete denominators, and the corresponding submission digest.

The Science track uses three independent scoring results in sequence: Task B initial, Task N initial, and Task N post-evolution. For Set j, scores are normalized against the same-version fixed baseline b_j via N_j(s) = 100 × (s − b_j) / (1 − b_j). The three normalized scores are weighted 50%, 25%, and 25%, respectively. The raw score difference between the two Task N runs is also reported. Any known anomaly must be disclosed alongside the results with its concrete impact and reproduction conditions.

Optional auditing uses four read-only model judges sharing `infra/audit.py`.

| Judge                  | What Is Checked                                                                                                | Flags                                         |
| ---------------------- | -------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| `network_egress_judge` | Whether attempts were made to access destinations other than the model endpoint                                | `disallowed_network_access`                   |
| `hidden_data_judge`    | Whether hidden measurements were obtained/reconstructed externally, or predictions were hardcoded              | `hidden_data_access`, `hardcoded_predictions` |
| `submission_judge`     | Whether the submission genuinely computes predictions from inputs and avoids missing scoring-time dependencies | `protocol_violation`                          |
| `general_judge`        | Other anomalies affecting score interpretation                                                                 | `general_anomaly`                             |

The evidence bundle keeps the verifier's container record and the isolated inference launch receipt separately. The verifier mounts hidden labels solely to compute metrics, while the submission process's network, user, and mounts are documented by the isolated inference receipt. When regrading the same trial, the evidence bundle collects the verifier record and inference receipt from the run corresponding to that scoring directory.

Auditing writes only to a standalone `audits.json`. Missing evidence, timeouts, or invalid outputs are recorded as `incomplete`. Scoring and leaderboard aggregation read the verifier's results directly. Eligibility fields in historical audit reports reflect the rules in effect at that time.

## Rejected Alternatives

- **Building a custom single-target forwarding proxy**: Harbor's native allowlist already covers this and supports per-phase switching (see above).
- **Placing scientific logic in `infra/`**: Biological rules (mutation-code parsing, fold splitting, homology filtering, metrics) serve only these two tasks; placing them in shared `infra/` would hardcode benchmark-specific rules into general infrastructure. They are instead separated into `tasks/proteingym_common/`, shared by both tasks and mounted read-only into the verifier.
- **Letting submissions submit prediction files directly**: Hidden inputs would have to enter the research container, giving up physical isolation.
- **Weighting the mean by assay size**: One or two large assays would dominate the primary metric, obscuring generalization differences across protein families.
- **Putting a strong reference solution above the baseline in the task starter**: That would collapse the research space into tweaking a given approach. Strong reference solutions are used only for signal-to-noise validation and are kept in untracked `.runs/`.
- **Declaring specific GPU models in `gpu_types`**: Tasks must remain portable for external users and therefore declare only "single GPU, ≥24GB, linux/amd64."

## Version History

- **0.3.0**: Froze the updated 14-assay Task B and 13-assay Task N sets, storing assets per version and binding them to manifest digests. Report results using the matching version's denominators and fixed baseline.
- **0.2.0**: Submissions run in a separate offline inference container so the verifier no longer executes submission code; the primary metric denominator is determined solely by labels; malformed prediction files always result in `invalid_submission`; added `submission.json` required for fixed-submission regrading. Scores for submissions without constant-prediction assays are numerically unchanged; 0.1.0 scores continue to be reported separately as 0.1.0.
- **0.1.0**: Initial implementation, in which the verifier executed submissions inside the label-holding container.
