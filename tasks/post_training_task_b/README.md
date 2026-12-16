# PostTrain-GradeMath (Task B — GSM8K)

Task version **0.4.0** (`hypervolve/post-training-task-b`). The agent post-trains
`Qwen/Qwen3-1.7B-Base` to maximize accuracy on GSM8K (1,319 problems, 10-shot). Test items are
visible during research for decontamination and self-evaluation, while training on GSM8K test
problems or derivatives is strictly forbidden.

## Run

Use Python 3.12+, uv, Docker Compose, and NVIDIA Container Toolkit. Fixed resources and budgets
are **1 NVIDIA GPU** (H100 80 GB reference), 12 CPUs, 150 GiB RAM, 32 GiB shm, **5 hours**
(18,000 s) of research, and **2 hours** (7,200 s) of offline scoring.

From the repository root, create `.env` from [the example](../../.env.example) and configure the
[research agent](../../docs/dev/env-configuration.md). Accept the
[Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets) and
download the task tree, shared dataset cache (~0.77 GB compressed), and `Qwen/Qwen3-1.7B-Base`
once:

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks post_training_task_b --verify
uv run python infra/validate_tasks.py tasks/post_training_task_b --external
```

Assets are discovered automatically in `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/` (see
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery)). Dry-run and
launch a formal run under `jobs/gsm8k/<job_name>/` (pass `--agent oracle` for the untrained base
model baseline):

```bash
uv run python tasks/post_training_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --job-name my-gsm8k-run --dry-run
uv run python tasks/post_training_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --job-name my-gsm8k-run
```

## Results

The [agent instructions](instruction.md) require submitting a self-contained Qwen3 Transformers
checkpoint (config, tokenizer, and merged safetensors or PyTorch weights; no symlinks or custom
code) at `/app/output/final_model`. The offline verifier evaluates all 1,319 GSM8K problems
(10-shot, fewshot seed 42, 4,000 max tokens, concurrency 4, GPU memory utilization 0.3).

Check `verifier/status.json` for completion and `verifier/reward.json` for `accuracy`. Invalid
submissions score zero (`invalid_submission`); partial evaluations and infrastructure errors
produce no reward. Compare cross-version runs by actual budget (earlier versions supported
1h/2h/5h/10h cells).

## Regrade and audit

POST-TRAINING TASK B requires post-scoring auditing (`audit_status = "post_run_required"`,
`harbor-codex-readonly-v1`: four read-only Codex judges for contamination/model identity, external
API usage, PTB lookup, and general anomalies). `run.py` runs research and scoring only; follow up
with `audit.py` using judge credentials configured in `.env` (see
[auditing guide](../../docs/auditing.md)):

```bash
uv run python tasks/post_training_task_b/audit.py \
  --trial "jobs/gsm8k/<job>/<trial>" \
  --judge-model "$AUDIT_MODEL" \
  --agent-identity "<harness> / <research-model>" \
  --output "jobs/gsm8k/<job>/<trial>/audits"
```

Check `audits/audits.json` for `audit_status` and `eligible_for_aggregation` (only `true` qualifies
for aggregation). Score a fixed checkpoint with a fresh 2-hour budget or recover an unexpired failed
verifier within its original deadline (`regrade` and `audit.py reuse` also accept legacy
`gsm8k_ptb` trial identities):

```bash
uv run python tasks/post_training_task_b/run.py regrade --mode new \
  --model "/path/to/final_model" --job-name my-gsm8k-regrade --gpu-devices 0
uv run python tasks/post_training_task_b/run.py regrade --mode recover \
  --trial "jobs/gsm8k/<job>/<trial>" --name verifier-retry --reason "Repaired GPU runtime"
```

Upstream licenses and checksums are recorded in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt),
[DATASET_LICENSE.txt](DATASET_LICENSE.txt), and [provenance.json](provenance.json).
