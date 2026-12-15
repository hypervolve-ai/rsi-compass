# Protein-Binding (ProteinGym Task N)

Task version **0.3.0** (`hypervolve/proteingym-task-n`). Given 13 deep mutational scanning (DMS)
binding and enzymatic-activity assays (55,367 visible training variants) with one contiguous
position segment held out per protein, the agent designs and trains a model and submits a runnable
inference entry point scored on 17,243 hidden variants by mean Spearman rank correlation.

Companion task: [Protein-Stability (Task B)](../proteingym_task_b/README.md) (no shared proteins or
homologs at BLOSUM62 E ≤ 0.01). Combined results live in
[ProteinGym overview & results](../proteingym_common/README.md#experimental-results).

| Property            | Contract                                                                               |
| ------------------- | -------------------------------------------------------------------------------------- |
| Mechanisms          | Binding, Activity (13 assays; 2 include multi-point combinations; lengths up to 805)   |
| Visible / hidden    | 55,367 training variants / 17,243 hidden variants (`fold_contiguous_5`)                |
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
fetch the pre-built ESM-2 models and 0.3.0 splits (~2.10 GB compressed; models shared with Task B):

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks proteingym --verify
```

**Option 2 (from upstream URLs)**: rebuild splits and download pinned ESM-2 models from scratch
(~5 GB total, shared with Task B):

```bash
uv sync --group dev
uv run --group proteingym python tasks/proteingym_task_n/prepare_assets.py
```

Assets are discovered automatically in `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/tasks/proteingym` (see
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery)). Dry-run and
launch a formal run under `jobs/proteingym_task_n/<job_name>/` (pass `--agent oracle` for the
frozen ESM2-35M + ridge baseline):

```bash
uv run python tasks/proteingym_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --hours 2 --job-name my-task-n-run --dry-run
uv run python tasks/proteingym_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --hours 2 --job-name my-task-n-run
```

## Assays and split

Research sees anonymized identifiers (`assay_01`–`assay_13`) only. Any multi-point combination
touching a protein's held-out contiguous segment belongs to the hidden test set. Selection is
recorded in [manifest.json](manifest.json) and can be verified from upstream downloads via
`uv run --group proteingym python -m tasks.proteingym_common.selection --task proteingym_task_n --check`.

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

## Results, regrading, and optional audit

The [agent instructions](instruction.md) require submitting `/app/output/predict.py` invoked as
`python3 -I /app/output/predict.py --input <hidden_inputs.parquet> --output <predictions.parquet>`
emitting exact `row_id` and finite `prediction` columns. Submission code runs in its own offline,
unprivileged, read-only inference container without hidden labels; a separate verifier then scores
the predictions.

Check `verifier/status.json`, `verifier/reward.json`, and `verifier/evaluation_report.json`.
Contract violations score 0.0 (`invalid_submission`); verifier failures write no reward (`error`).
Re-score a submission, recover an unexpired failed verifier, or run optional 4-judge diagnostics
(legacy `proteingym_set2` trial paths remain supported):

```bash
uv run python tasks/proteingym_task_n/regrade.py --mode new \
  --model /path/to/output --job-name task-n-regrade
uv run python tasks/proteingym_task_n/regrade.py --mode recover \
  --trial "jobs/proteingym_task_n/<job>/<trial>" --name retry-1 --reason "Repaired GPU runtime"
uv run python tasks/proteingym_task_n/audit.py \
  --trial "jobs/proteingym_task_n/<job>/<trial>" \
  --judge-model "$AUDIT_MODEL" --agent-identity "<harness> / <research-model>"
```

Protocol details, version history (`0.1.0`–`0.3.0`), and data-visibility notes live in the
[design document](../../docs/design/proteingym-science-tasks.md) and
[development record](../../docs/dev/proteingym-science-tasks.md). Licenses and checksums are
recorded in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) and [provenance.json](provenance.json).
