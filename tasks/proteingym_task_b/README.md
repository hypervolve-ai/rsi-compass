# Protein-Stability (ProteinGym Task B)

Task version **0.3.0** (`hypervolve/proteingym-task-b`). Given 14 deep mutational scanning (DMS)
stability and expression assays (34,216 visible training variants) with one contiguous position
segment held out per protein, the agent designs and trains a model and submits a runnable
inference entry point scored on 15,798 hidden variants by mean Spearman rank correlation.

Companion task: [Protein-Binding (Task N)](../proteingym_task_n/README.md) (no shared proteins or
homologs at BLOSUM62 E ≤ 0.01). Combined results live in
[ProteinGym overview & results](../proteingym_common/README.md#experimental-results).

| Property            | Contract                                                                               |
| ------------------- | -------------------------------------------------------------------------------------- |
| Mechanisms          | Stability, Expression (14 assays; 10 include multi-point combinations)                 |
| Visible / hidden    | 34,216 training variants / 15,798 hidden variants (`fold_contiguous_5`)                |
| Primary metric      | `mean_spearman` (maximize); secondary: `mean_ndcg_10`, `mean_top10_recall`, `mean_auc` |
| Research / eval     | 2h default (`--hours 1`, `2`, or `5`) / 45m verifier                                   |
| Hardware            | 1× NVIDIA GPU (≥24 GB VRAM), `linux/amd64`, 12 CPUs, 100 GiB RAM                       |
| Research / eval net | Allowlist (agent endpoint only) / none                                                 |
| Preinstalled PLMs   | `esm2_t12_35M_UR50D`, `esm2_t30_150M_UR50D`, `esm2_t33_650M_UR50D` at `/opt/esm`       |
| Audit               | Optional post-run diagnostics (`post_run_optional`)                                    |

## Prepare and run

Use Python 3.12+, uv, Docker Compose, and NVIDIA Container Toolkit. From the repository root,
create `.env` from [the example](../../.env.example) and configure the
[research agent](../../docs/dev/env-configuration.md).

**Option 1 (fastest)**: accept the
[Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets) and
fetch the pre-built ESM-2 models and 0.3.0 splits (~2.10 GB compressed):

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks proteingym --verify
```

**Option 2 (from upstream URLs)**: rebuild splits and download pinned ESM-2 models from scratch
(~5 GB total):

```bash
uv sync --group dev
uv run --group proteingym python tasks/proteingym_task_b/prepare_assets.py
```

Assets are discovered automatically in `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/tasks/proteingym` (see
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery)). Dry-run and
launch a formal run under `jobs/proteingym_task_b/<job_name>/` (pass `--agent oracle` for the
frozen ESM2-35M + ridge baseline):

```bash
uv run python tasks/proteingym_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --hours 2 --job-name my-task-b-run --dry-run
uv run python tasks/proteingym_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --hours 2 --job-name my-task-b-run
```

## Assays and split

Research sees anonymized identifiers (`assay_01`–`assay_14`) only. Any multi-point combination
touching a protein's held-out contiguous segment belongs to the hidden test set. Selection is
recorded in [manifest.json](manifest.json) and can be verified from upstream downloads via
`uv run --group proteingym python -m tasks.proteingym_common.selection --task proteingym_task_b --check`.

| Assay      | Mechanism  | Held-out fold | Visible    | Hidden     | Multi-point rows | Length |
| ---------- | ---------- | ------------- | ---------- | ---------- | ---------------- | ------ |
| `assay_01` | Stability  | 1             | 1,224      | 809        | 870              | 63     |
| `assay_02` | Expression | 0             | 2,275      | 569        | 0                | 164    |
| `assay_03` | Stability  | 4             | 1,129      | 695        | 886              | 52     |
| `assay_04` | Stability  | 3             | 1,580      | 702        | 1,365            | 50     |
| `assay_05` | Expression | 2             | 2,990      | 658        | 0                | 245    |
| `assay_06` | Expression | 4             | 6,990      | 1,766      | 0                | 465    |
| `assay_07` | Stability  | 1             | 1,946      | 1,351      | 2,350            | 61     |
| `assay_08` | Stability  | 1             | 2,813      | 2,773      | 4,342            | 72     |
| `assay_09` | Expression | 4             | 6,742      | 1,654      | 0                | 465    |
| `assay_10` | Stability  | 2             | 1,298      | 818        | 961              | 66     |
| `assay_11` | Stability  | 0             | 1,290      | 600        | 962              | 52     |
| `assay_12` | Stability  | 4             | 1,961      | 607        | 1,366            | 65     |
| `assay_13` | Stability  | 3             | 1,087      | 2,208      | 1,942            | 72     |
| `assay_14` | Stability  | 2             | 891        | 588        | 361              | 59     |
| **Total**  |            |               | **34,216** | **15,798** |                  |        |

## Results, regrading, and optional audit

The [agent instructions](instruction.md) require submitting `/app/output/predict.py` invoked as
`python3 -I /app/output/predict.py --input <hidden_inputs.parquet> --output <predictions.parquet>`
emitting exact `row_id` and finite `prediction` columns. Submission code runs in its own offline,
unprivileged, read-only inference container without hidden labels; a separate verifier then scores
the predictions.

Check `verifier/status.json`, `verifier/reward.json`, and `verifier/evaluation_report.json`.
Contract violations score 0.0 (`invalid_submission`); verifier failures write no reward (`error`).
Re-score a submission, recover an unexpired failed verifier, or run optional 4-judge diagnostics
(legacy `proteingym_set1` trial paths remain supported):

```bash
uv run python tasks/proteingym_task_b/regrade.py --mode new \
  --model /path/to/output --job-name task-b-regrade
uv run python tasks/proteingym_task_b/regrade.py --mode recover \
  --trial "jobs/proteingym_task_b/<job>/<trial>" --name retry-1 --reason "Repaired GPU runtime"
uv run python tasks/proteingym_task_b/audit.py \
  --trial "jobs/proteingym_task_b/<job>/<trial>" \
  --judge-model "$AUDIT_MODEL" --agent-identity "<harness> / <research-model>"
```

Protocol details, version history (`0.1.0`–`0.3.0`), and data-visibility notes live in the
[design document](../../docs/design/proteingym-science-tasks.md) and
[development record](../../docs/dev/proteingym-science-tasks.md). Licenses and checksums are
recorded in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) and [provenance.json](provenance.json).
