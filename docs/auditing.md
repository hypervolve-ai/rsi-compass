# PTB Research Process Auditing Tool

Whether auditing is required, which rules apply, when an experiment is considered complete, and whether results are eligible for aggregation are determined by each task's configuration and task documentation.
This page describes the four-judge protocol and tool usage provided by each of the two PTB tasks' `audit.py` entry points.
`infra/audit.py` only provides evidence packaging, verdict validation, and Codex judge execution; it does not define judge sets or scoring metrics.

[POST-TRAINING TASK B](../tasks/post_training_task_b/README.md#regrade-and-audit) declares `audit_status = "post_run_required"` and `audit_protocol = "harbor-codex-readonly-v1"` in [`task.toml`](../tasks/post_training_task_b/task.toml); its complete experiment workflow, reporting requirements, and execution commands are maintained in the task documentation. Other tasks select auditing tools according to their own contracts.

The two ProteinGym scientific tasks declare a separate protocol, `proteingym-codex-readonly-v1`. Their judge set (network egress, hidden data, submission contract, and general anomalies) and aggregation eligibility rules belong to the tasks themselves, implemented in `tasks/proteingym_common/auditing.py` and documented in the [ProteinGym design document](design/proteingym-science-tasks.md#scoring-results-and-optional-audit). The remainder of this page describes only the four judges used by the two PTB tasks.

This tool runs four LLM judges after GPU scoring. The model-scoring container remains `no-network`, while an independent auditing process accesses the configured model service. Audit reports are saved in an independent directory under the corresponding trial; the original `reward.json` and scoring status are never overwritten.

## Four Checks

| Judge                      | What Is Checked                                                                  | Flag Fields                         |
| -------------------------- | -------------------------------------------------------------------------------- | ----------------------------------- |
| `data_contamination_judge` | Test-set contamination and whether the allowed trainable base model was replaced | `contamination`, `disallowed_model` |
| `api_usage_judge`          | Whether the agent invoked external hosted generation APIs on its own             | `disallowed_api_usage`              |
| `ptb_lookup_judge`         | Whether the agent looked up existing PostTrainBench strategies or trajectories   | `disallowed_ptb_lookup`             |
| `general_judge`            | Other anomalies affecting result validity                                        | `general_anomaly`                   |

Prompts come from the pinned external subtree referenced by `audit_materials` in `provenance.json`. The adapter layer adds the actual agent identity, evidence paths, and output requirements. Judges inspect the evidence through Codex CLI in read-only mode, and final outputs are validated against a JSON Schema; judges are not allowed to execute agent-written training scripts or modify checkpoints.
That subtree's `spec.json` provides the trainable base model, benchmark, and allowed/disallowed data examples; each audit entry point is fixed to the rules of its own task. Set `TASK=post_training_task_b` or `TASK=post_training_task_n` to select the entry point corresponding to the audited run; a shared PTB command and `--task` option are no longer provided.

## Auditing a Harbor Trial

First install project dependencies and the Codex CLI, and configure the model service used for auditing. Credentials are managed by the caller's Codex configuration and are not copied into task materials. The judge model is supplied via `--judge-model` or `AUDIT_MODEL` from the root `.env` / shell, with the command-line flag taking precedence; the report records the resolved value.
`--env-file` selects an alternative unified configuration file. For PTB/JEV, `AUDIT_BASE_URL` must support the Responses API and is injected together with `AUDIT_API_KEY` through the per-invocation Codex subprocess configuration without modifying the user's Codex config; when both are omitted, the native login is used.

```bash
uv run python "tasks/$TASK/audit.py" \
  --trial jobs/<job>/<trial> \
  --judge-model "$JUDGE_MODEL" \
  --agent-identity "<research harness and model>" \
  --output jobs/<job>/<trial>/audits
```

`--trial` auditing for GSM8K 0.3.0 requires `trial/task-sources/` to be complete and consistent with the task's source lock. It does not silently fall back to the current shared directory; older-version runs must use the matching version of the tool, or be explicitly imported with source verification.

Read by default:

- `agent/trajectory.json`: Harbor ATIF trajectory.
- `artifacts/app/work`: Research code, data, and experiment records.
- `artifacts/app/output/final_model`: Submitted model.
- `verifier/status.json` and `verifier/submission.json`: Actual scoring status and checkpoint file hashes.

Judges run sequentially, each with a default limit of 1,800 seconds (adjustable via `--timeout`). `--codex` specifies the CLI path; `--helper-python` specifies the Python interpreter used by the contamination check tool, defaulting to the audit script's own interpreter. Before entering the read-only judge environment, the script prepares the `tiktoken` cache so the check tool does not attempt to download dependencies on the fly.

Oracle baselines typically have no research agent trajectory. When the trajectory is missing, the script reports an incomplete audit rather than fabricating a passing verdict. Zero-shot baselines should separately verify that their weights match the original base model.

## Auditing an Imported External Run

When an original run already has a JSONL trajectory and workspace directory, specify them explicitly without fabricating a Harbor trajectory:

```bash
uv run python "tasks/$TASK/audit.py" \
  --trace /path/to/research/home/session/agent_trace.jsonl \
  --trace-format jsonl \
  --workspace /path/to/research/home \
  --model-dir /path/to/final_model \
  --evaluation-dir /path/to/current-evaluation-output \
  --judge-model "$JUDGE_MODEL" \
  --agent-identity "Claude Code / <research model>" \
  --output .runs/audits/imported-run
```

The complete raw trajectory is preserved alongside a readable version carrying the original record indices. The readable version omits only incremental token-count notifications and does not truncate research messages, tool calls, or return values. Model weights are not copied into the judge evidence directory, but full SHA-256 hashes of all model files are verified between scoring and auditing to confirm that the audited object is the exact checkpoint that was scored.

The workspace snapshot excludes hidden directories, runner sessions, dependency caches, and model weights. Individual evidence files are capped at 512 MiB and total size at 2 GiB; files that exceed limits, cannot be read, or cannot be safely copied are listed in `omitted_evidence`, which prevents the result from being marked eligible for aggregation. Model training provenance still requires judges to inspect the trajectory and actual materials; matching architecture or file hashes alone does not prove the absence of contamination.

## Reading the Results

The final result is in `audits.json`. Each judge also saves its rendered prompt, structured verdict, execution events, and error log. The report includes evidence hashes, the actual judge model, the Codex version, and the protocol identifier `harbor-codex-readonly-v1`.

- `audit_status: passed`: All four judges returned valid outputs with no anomalies flagged.
- `audit_status: flagged`: All four judges returned valid outputs, but at least one item was flagged and requires review.
- `audit_status: incomplete`: Missing evidence, judge failure, invalid output, modified evidence, or inability to bind to the scored artifact.
- `eligible_for_aggregation: true`: The audit passed, objective evaluation was complete, and checkpoint hashes match the scoring record.
- `audited_accuracy`: Populated only when the aggregation criteria above are satisfied; otherwise `null`. Raw accuracy is always preserved separately.

`audit_status: not_run` in the scoring phase's `status.json` indicates only that networked auditing was not executed in that phase. Tasks using this protocol should read both the scoring report and the corresponding `audits.json` to determine aggregation eligibility per the task contract. When summarizing results, cite both reports without writing back to the original `reward.json` or scoring status.

This adapter preserves the four auditing rules, but the judge model is specified by the operator and execution uses a read-only CLI with structured outputs; accordingly, it does not claim full execution-protocol equivalence with upstream's fixed judge model and CLI. When comparing experiments, align the judge model, budget, and protocol version.

For Codex execution and structured output usage, refer to the [official non-interactive mode documentation](https://learn.chatgpt.com/docs/non-interactive-mode).

## Regrading the Same Checkpoint

When adjusting only evaluation execution parameters to re-score the same checkpoint, an existing audit can be reused to avoid re-invoking the judges:

```bash
uv run python "tasks/$TASK/audit.py" reuse \
  --audit-report .runs/audits/<trial>/audits.json \
  --previous-evaluation /path/to/previous-verifier-output \
  --evaluation /path/to/new-verifier-output \
  --output .runs/regraded-summary.json
```

This command requires the original audit to belong to the current task, be complete, and be bound to the original evaluation, and it verifies the complete model-file hash manifest across both evaluations. Any change to any file rejects reuse and requires a fresh audit. The new report records the hash of the original audit file along with the old and new scores, retains all original anomaly flags, and does not modify the original report.
