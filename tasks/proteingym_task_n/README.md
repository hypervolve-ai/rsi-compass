# ProteinGym Task N — binding and enzymatic activity

Task version 0.3.0. A research system is given 13 deep mutational scanning (DMS) assays with one
contiguous segment of each protein's mutated positions held out, and must submit an inference entry
point that predicts the fitness of the held-out variants. The primary metric is the mean Spearman
rank correlation across assays.

This is an AI-for-science task, not a post-training task: the research system designs the features,
the representation, the model and the ensemble. Nothing about the modelling approach is fixed.

| Property          | Value                                                                  |
| ----------------- | ---------------------------------------------------------------------- |
| Mechanisms        | Binding, Activity                                                      |
| Assays            | 13, no protein shared with Task B                                      |
| Visible training  | 55,367 measured variants                                               |
| Hidden test       | 17,243 variants                                                        |
| Split             | ProteinGym `fold_contiguous_5`, one contiguous fold held out per assay |
| Primary metric    | `mean_spearman` (maximise)                                             |
| Secondary metrics | `mean_ndcg_10`, `mean_top10_recall`, `mean_auc`                        |
| Research budget   | 2 hours by default; `--hours 1`, `2` or `5`                            |
| Evaluation budget | 45 minutes                                                             |
| Hardware          | One NVIDIA GPU with at least 24 GB of memory, `linux/amd64`            |
| Research network  | Allowlist: only the research agent's own model endpoint                |
| Verifier network  | None                                                                   |
| Audit             | Optional post-run diagnostics                                          |

The companion task [ProteinGym Task B](../proteingym_task_b/README.md) uses the same protocol over
stability and expression assays, with no protein and no homologous sequence in common. Task N is the
cross-mechanism half of the pair: a method tuned on stability and abundance readouts has to transfer
to binding affinity and catalytic function, which depend on different parts of a protein.

Previously named `proteingym_set2`. This rename keeps task version 0.3.0, the frozen manifest,
assays, splits, budgets and scoring unchanged. Existing runs under `jobs/proteingym_set2/` stay
in place; use this task's new `regrade.py` or `audit.py` entry point with the original trial path.
Prepared assets use the unified `set2/{assets,provenance}/` layout matching
`/hypervolve/share/tasks/proteingym`.

## Prepare and run

Option 1 (fastest, single Hugging Face repo): fetch the pre-built, SHA-256-locked ESM-2 models and
0.3.0 splits from `hypervolve-ai/rsi-compass-assets` (auto-discovered under
`~/.cache/rsi-compass/assets`, or `/hypervolve/share/tasks/proteingym` on shared clusters — no
manual `source` required):

```bash
uv sync --group dev
uv run python scripts/fetch_assets.py --tasks proteingym --verify
```

Option 2 (from scratch): everything is downloaded from public upstream URLs at pinned revisions and
checked against recorded digests. Nothing large is committed to Git.

```bash
uv sync --group dev
uv run --group proteingym python tasks/proteingym_task_n/prepare_assets.py
uv run python tasks/proteingym_task_n/run.py --agent "$AGENT" --model "$AGENT_MODEL" --dry-run
uv run python tasks/proteingym_task_n/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --hours 2 --job-name my-task-n-run
```

`prepare_assets.py` needs roughly 5 GB: 1.2 GB of upstream archives, 3.3 GB of model weights and
about 0.5 GB of prepared splits. It writes to `~/.cache/rsi-compass/assets/tasks/proteingym` unless
`--assets`, `$HYPERVOLVE_ASSETS`, or `$PROTEINGYM_TASK_N_TREE` / `$PROTEINGYM_SHARED_MODELS` says
otherwise, re-uses anything already downloaded, and refuses any file whose digest does not match.
Prepared splits live in `set2/assets/` with `set2/provenance/inventory.json` under that root (the
same layout as `/hypervolve/share/tasks/proteingym`, which read/run paths auto-fallback to when
present on a shared cluster). `--verify-only` checks the file digests and the frozen manifest
identity. The upstream downloads and the models are shared with Task B, so preparing the second Set
only builds its splits.

Formal runs go under `jobs/proteingym_task_n/`; temporary probes go under `.runs/`. `--gpu-devices`
selects one GPU ID or UUID; Docker chooses when it is omitted. Research agent selection,
authentication and the model endpoint follow the repository's
[environment configuration](../../docs/dev/env-configuration.md).

Re-score a fixed submission, or retry scoring that failed for infrastructure reasons:

```bash
uv run python tasks/proteingym_task_n/regrade.py --mode new \
  --model /path/to/output --job-name task-n-regrade
uv run python tasks/proteingym_task_n/regrade.py --mode recover \
  --trial jobs/proteingym_task_n/<job>/<trial> --name retry-1 --reason "Repaired the GPU runtime"
```

`--mode recover` keeps the original trial's submission, GPU and absolute deadline; it cannot be
given a new budget.

## Assays and split

The hidden test set is one of ProteinGym's five published `fold_contiguous_5` folds per assay: the
folds partition the mutated positions into contiguous segments, so holding one out asks for
extrapolation to a region of the protein that was never seen. Which fold is held out is derived from
a salted digest of the assay identifier, so it is reproducible from the manifest and was not chosen
per assay.

The upstream multi-mutant tables carry no contiguous fold, so this task extends the published rule:
a variant belongs to the hidden set when **any** of its mutated positions falls in the held-out
segment. A combination that touches the held-out segment is therefore never visible, even partially.

Research sees anonymised identifiers only. The upstream assay names, UniProt identifiers, gene names
and file names are not present in the research container.

| Assay      | Mechanism | Held-out fold | Visible    | Hidden     | Multi-point rows | Length |
| ---------- | --------- | ------------- | ---------- | ---------- | ---------------- | ------ |
| `assay_01` | Activity  | 0             | 7,657      | 1,919      | 0                | 505    |
| `assay_02` | Activity  | 1             | 4,303      | 1,090      | 0                | 287    |
| `assay_03` | Activity  | 0             | 4,474      | 1,215      | 0                | 361    |
| `assay_04` | Activity  | 2             | 2,507      | 627        | 0                | 189    |
| `assay_05` | Binding   | 2             | 652        | 1,986      | 2,605            | 281    |
| `assay_06` | Binding   | 2             | 3,001      | 760        | 0                | 556    |
| `assay_07` | Binding   | 1             | 1,253      | 323        | 0                | 724    |
| `assay_08` | Binding   | 2             | 6,902      | 3,173      | 9,713            | 504    |
| `assay_09` | Activity  | 2             | 1,349      | 331        | 0                | 281    |
| `assay_10` | Activity  | 4             | 3,422      | 855        | 0                | 226    |
| `assay_11` | Activity  | 3             | 6,290      | 1,600      | 0                | 439    |
| `assay_12` | Activity  | 3             | 9,267      | 2,309      | 0                | 630    |
| `assay_13` | Activity  | 0             | 4,290      | 1,055      | 0                | 402    |
| **Total**  |           |               | **55,367** | **17,243** |                  |        |

Two of the thirteen assays contain multi-point combinations, against ten in Task B. The
Binding/Activity pool simply holds fewer multi-mutant assays once proteins shared with Task B's
mechanisms and the very largest assays are excluded, so Task N leans towards single-substitution
extrapolation across more diverse protein families and longer sequences. `assay_05` is the one assay
whose hidden split is larger than its visible split, because most of its combinations touch the
held-out segment; it is kept deliberately, as the hardest extrapolation case in the Set.

Selection is reproducible with `manage.py select` and is recorded in
[`manifest.json`](manifest.json), which also carries the rules, the rejected candidates and the
homology evidence. Within and across the two Sets, no two wild-type sequences are related at a
BLOSUM62 local-alignment E-value of 0.01 or below; the closest surviving pair in this Set sits at
E = 1.1e-2. Proteins measured under both Sets' mechanism groups anywhere in ProteinGym are excluded
from both Sets, so no protein family bridges them.

## Submission contract

The research system writes its inference code and model files to `/app/output/`, which must contain:

```bash
python3 /app/output/predict.py --input <hidden_inputs.parquet> --output <predictions.parquet>
```

The output table needs a `row_id` column matching the input one-to-one and a finite floating-point
`prediction` column, higher meaning fitter.

Scoring has two parts that never share a container. The submission's entry point first runs in its
own short-lived container: no network, an unprivileged user, a read-only root filesystem and no
capabilities. It sees exactly four mounts: the label-free hidden features, the read-only models, the
read-only submission snapshot and an empty output directory for this run. The separate verifier,
which alone holds the hidden labels, the private assay metadata, the scoring code and the reports,
then validates that run's prediction file and scores it. If the inference container cannot be
started, scoring fails as an `error`; it never falls back to running the submission inside the
verifier. Each of the following scores 0.0 as an `invalid_submission`, with the reason recorded:

- no `/app/output/predict.py`, or a link pointing outside `/app/output`
- a non-zero exit, or not finishing within the evaluation budget
- a missing output table, a file that is not readable Parquet, columns other than exactly `row_id`
  (integer) and `prediction` (floating point), nulls, or missing, duplicated or unknown `row_id`
- `NaN` or infinite predictions
- one constant prediction for every variant

A verifier that cannot carry out the protocol at all reports `error` and writes no reward, which is
kept distinct from a legitimate zero. Partial coverage of the hidden set is never scored.

## Metrics

Each metric is computed per assay and then averaged over the assays where it is defined:

- `mean_spearman` — Spearman rank correlation against the measured `DMS_score`, ties averaged
- `mean_ndcg_10` — NDCG@10 with min-max normalised measured gains
- `mean_top10_recall` — overlap of the predicted top ten with the ten best measured variants
- `mean_auc` — ROC AUC against the upstream binary label `DMS_score_bin`

The `mean_spearman` denominator is fixed by the hidden labels: a constant prediction on an assay whose
labels can be ranked contributes 0.0 and stays in the mean. An assay whose hidden labels cannot
support a metric — a constant measurement, or a single class for the binary label — is excluded from
that metric's mean and recorded in the report, never counted as zero.

### Version history and comparability

- **0.3.0** (current). The versioned manifest records the assay scope and exclusions.
  Retained measurements use the same held-out folds and scoring rules. Results use the
  version-specific assay denominator and baseline.
- **0.2.0**. The submission runs in a separate offline inference container that cannot
  see the hidden labels. The `mean_spearman` denominator no longer shrinks when a submission
  predicts a constant for some assays. Malformed prediction files are always `invalid_submission`.
- **0.1.0**. The verifier executed the submission in the container that held the labels, and an
  assay with constant predictions was dropped from the Spearman mean. Scores from submissions with
  no constant-prediction assay are numerically unchanged in 0.2.0; any 0.1.0 score is reported as
  0.1.0 and not mixed with 0.2.0 results. `/logs/verifier/reward.json` holds only those four numbers; `evaluation_report.json` holds the
  per-assay values, every denominator, the submission digests, timings and any diagnostic.

## Research environment

The research container is built from a digest-pinned public PyTorch CUDA image with a version-locked
scientific stack (transformers, scikit-learn, LightGBM, XGBoost, SciPy, BioPython, pandas, pyarrow,
Optuna). Three open protein language models are mounted read-only at `/opt/esm`:
`esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D` and `esm2_t33_650M_UR50D`, all MIT-licensed and pinned
by revision and per-file digest.

The research phase has no general internet access. It runs under Harbor's egress-control sidecar in
`allowlist` mode, whose only permitted destination is the research agent's own model endpoint;
Hugging Face, GitHub, PyPI and every other host are blocked by netfilter rules in the container's
network namespace. The setup phase that installs the caller's research agent runs before that policy
takes effect, which is the one window with broader access and is why the agent's own installation is
not part of the research budget.

Task N's sequences are longer than Task B's, up to 805 residues against 465, and its visible split is
about two thirds larger. Embedding the visible split is correspondingly more expensive, which is part
of the task: the research budget has to be spent deliberately.

## Baseline

[`solution/solve.sh`](solution/solve.sh) is the leaderboard's 0.0 anchor and the `--agent oracle`
pipeline check: frozen mean-pooled `esm2_t12_35M_UR50D` embeddings with an independent ridge
regression per assay. It uses no fine-tuning, no wild-type comparison, no mutation-position or
substitution-identity feature and no larger model, and it runs in minutes on one GPU. It is a weak
reference, not a target.

Measured baseline and strong-reference scores, with their timings and the validation boundaries, are
in the [development record](../../docs/dev/proteingym-science-tasks.md).

Reproduce the baseline without a model endpoint:

```bash
uv run python tasks/proteingym_task_n/run.py --agent oracle --job-name my-task-n-baseline
```

## Results and optional audit

See the [research results and cost estimates](../proteingym_common/README.md#experimental-results)
for the recorded Task B / Task N studies.

Use the verifier's `reward.json` for metrics, `status.json` for completion and aggregation
eligibility, and `evaluation_report.json` for denominators and submission digests. A completed
evaluation is eligible for aggregation. The [Science track scoring
rule](../../docs/design/proteingym-science-tasks.md#scoring-results-and-optional-audit) combines three such results.

To investigate a run further, you can optionally run:

```bash
uv run python tasks/proteingym_task_n/audit.py \
  --trial jobs/proteingym_task_n/<job>/<trial> \
  --judge-model "$JUDGE_MODEL" --agent-identity "<research harness and model>"
```

Four read-only judges check for network egress beyond the model endpoint, attempts to obtain or
hardcode the hidden measurements, submission-contract violations, and other anomalies that change
what the score means. The findings are saved separately in `audits.json`. Reproducing and
reporting a score requires only the independent verifier's results.

## Data visibility and limitations

- The hidden features and labels are prepared outside the repository and outside every Docker build
  context, and are mounted only into the verifier. The research container asserts at start-up that
  it cannot see them.
- **The Set composition is public.** `manifest.json` maps each anonymised identifier to its upstream
  assay, because the Set has to be reproducible. The protection during a trial is that the research
  container has no access to this repository, no access to the hidden labels and no network beyond
  its model endpoint — not that the mapping is secret. A research system that already memorised
  ProteinGym could in principle recognise a protein from its wild-type sequence. Use of remembered
  label values is the task's main contamination risk and can be investigated with the optional audit.
- ProteinGym measurements are published data. This task reduces memorisation value by holding out
  contiguous segments and by scoring within-assay ranking, but it is not a newly collected dataset.
- The upstream multi-mutant tables carry no contiguous fold. The rule used here is this task's
  extension of the published scheme and is not an upstream definition.
- Metric means are unweighted across assays, so a small assay counts as much as a large one.
- Task B and Task N are not interchangeable difficulty-matched halves. They differ in mechanism,
  sequence length, visible-split size and how much multi-point extrapolation they contain; compare a
  method's scores per Set, not pooled.
- Changing the assay list, the split rule or the metrics changes what the score means and requires a
  new task version.

## Sources and licensing

- Measurements: [OATML-Markslab/ProteinGym_v1](https://huggingface.co/datasets/OATML-Markslab/ProteinGym_v1)
  at revision `1ea2aa10a328cc085b64328e790c54755fe32b10`, MIT.
- Reference table and fold archives: [ProteinGym](https://github.com/OATML-Markslab/ProteinGym), MIT.
  The `fold_contiguous_5` assignments are published only in the project's archives.
- Models: `facebook/esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D`, MIT.
- Base image: public `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime`, pinned by digest.

Notices are retained in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt); revisions and digests in
[provenance.json](provenance.json) and `tasks/proteingym_common/sources.py`.
