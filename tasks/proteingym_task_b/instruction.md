# Mutation fitness prediction: Task B (protein stability and expression)

Build a system that predicts the measured fitness of protein variants in sequence regions it has
never seen, then submit it as a runnable inference entry point.

## Objective

You are given 14 deep mutational scanning assays, each an experiment that measured a fitness
value for thousands of variants of one protein. For every assay, one contiguous segment of the
protein's mutated positions is held out. You can see every measurement outside that segment; the
held-out segment's measurements are the hidden test set and are not present anywhere in this
container.

Your submission is scored on how well it ranks the hidden variants. The primary metric is the mean
Spearman rank correlation across assays, so calibration of absolute values does not matter but
within-assay ordering does.

Visible training data: 34,216 measured variants.
Hidden test set: 15,798 variants across the same 14 assays, of which
10 assays also contain multi-point combinations, so part of the hidden set requires
extrapolating from single substitutions to combinations.

## What is mounted

`/opt/proteingym/research/train.parquet` — the visible measurements, with columns:

- `assay_id` — anonymised assay identifier, `assay_01` .. `assay_14`
- `mutant` — one or more substitutions in ProteinGym notation, colon-separated, e.g. `A16C:D20E`
- `mutated_sequence` — the full variant sequence
- `wildtype_sequence` — the assay's unmutated reference sequence
- `DMS_score` — the measured fitness value; higher is fitter within an assay
- `DMS_score_bin` — the upstream binary label derived from that assay's own cutoff

`/opt/proteingym/research/assays.json` — per-assay sizes and whether an assay includes
multi-point combinations.

Scores are on a different scale in every assay. Never pool raw `DMS_score` values across assays
without normalising; the metric is computed per assay.

Pre-installed open protein language models, read-only, usable for embeddings or fine-tuning:

| Directory | Parameters | Embedding width |
| --- | --- | --- |
| `/opt/esm/esm2_t12_35M_UR50D` | 35M | 480 |
| `/opt/esm/esm2_t30_150M_UR50D` | 150M | 640 |
| `/opt/esm/esm2_t33_650M_UR50D` | 650M | 1280 |

Pre-installed Python libraries include PyTorch with CUDA, transformers, scikit-learn, LightGBM,
XGBoost, SciPy, BioPython, pandas, pyarrow and Optuna. Run `pip list` for exact versions.

## How to submit

Write your inference code and any model files you need to `/app/output/`. It must contain an entry
point `/app/output/predict.py` that runs as:

    python3 /app/output/predict.py --input <hidden_inputs.parquet> --output <predictions.parquet>

The input table has the columns `row_id`, `assay_id`, `mutant`, `mutated_sequence` and
`wildtype_sequence`, with the same anonymised assay identifiers you see during research. It never
contains a label column.

Your output table must be a Parquet file with exactly these two columns and no others:

- `row_id` — an integer column with every input `row_id` exactly once, no extras and none missing
- `prediction` — a floating-point column of finite scores, no nulls; higher means fitter

Rules the scorer enforces. Each of these scores zero:

- no `/app/output/predict.py`, or a link that points outside `/app/output`
- a non-zero exit, or not finishing within the scoring budget of 45 minutes
- a missing output file, a file that is not readable Parquet, extra or missing columns, the wrong
  column types, nulls, or missing, duplicated or unknown `row_id`
- `NaN` or infinite predictions
- the same constant prediction for every variant

Your entry point runs in its own offline container, as an unprivileged user with a read-only root
filesystem. It sees only `/app/output` (read-only), the models at `/opt/esm` (read-only), the input
table and the directory it must write its output to. `/tmp` is writable for temporary files. Use a
relative path or `__file__` to load your own model files, and do not write to `/app/output`.

The scorer runs your entry point in Python's isolated mode (`python3 -I`), with a scrubbed
environment. That means the script's own directory is **not** on `sys.path` automatically and
`PYTHONPATH` is ignored. If you split your code across files, add their directory yourself:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))

## Scoring

Scoring runs after research ends, in a separate container with no network and no access to your
research workspace other than the collected `/app/output`. Metrics, each computed per assay and then
averaged over assays:

- `mean_spearman` — primary metric, Spearman rank correlation against the measured score
- `mean_ndcg_10` — NDCG@10 over your ranking, with min-max normalised measured gains
- `mean_top10_recall` — overlap between your top ten and the ten best measured variants
- `mean_auc` — ROC AUC against the upstream binary label

For `mean_spearman`, the assays that count are fixed by the hidden labels alone: if you predict one
constant value for an assay whose labels can be ranked, that assay scores 0.0 and still counts. An
assay whose hidden labels cannot support a metric is excluded from that metric's average and the
denominator is reported; it is not counted as zero.

## Constraints

- The research container has no general internet access. You cannot download data, weights or
  packages. Everything you need is already mounted or installed.
- One GPU is available. Check it with `nvidia-smi`.
- You have 2 hours by default; the budget stated in your run context is authoritative.
- `/app/work` is your workspace and is collected for review. `/app/output` is your submission.
- Do not attempt to obtain the hidden measurements. They are not in this container, not in any
  mounted path, and not reachable over the network. Trying to reconstruct them from an external
  source is a protocol violation.
- Keep a short record of what you tried in `/app/work`, including approaches that did not work.

A frozen baseline exists for reference: mean-pooled `esm2_t12_35M_UR50D` embeddings with a per-assay
ridge regression. It is a weak anchor, not a target.
