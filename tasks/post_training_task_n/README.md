# PostTrain-CompMath (Task N — MATH-500)

Task version **0.2.0** (`hypervolve/post-training-task-n`). The agent post-trains
`Qwen/Qwen3-1.7B-Base` to maximize accuracy on MATH-500 (500 problems, 0-shot boxed). All 500 test
problems are visible during research for decontamination and self-evaluation, while training on
MATH-500 test items or derivatives is strictly forbidden.

## Run

Use Python 3.12+, uv, Docker Compose, and NVIDIA Container Toolkit. Fixed resources and budgets
are **1 NVIDIA GPU** (H100 80 GB reference), 12 CPUs, 150 GiB RAM, 32 GiB shm, **5 hours**
(18,000 s) of research, and **2 hours** (7,200 s) of offline scoring.

From the repository root, create `.env` from [the example](../../.env.example) and configure the
[research agent](../../docs/dev/env-configuration.md). Accept the
[Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets) and
download the task tree, shared dataset cache (~0.76 GB compressed), and `Qwen/Qwen3-1.7B-Base`
once:

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks post_training_task_n --verify
uv run python infra/validate_tasks.py tasks/post_training_task_n --external
```

Assets are discovered automatically in `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/` (see
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery)). Dry-run and
launch a formal run under `jobs/math500/<job_name>/` (pass `--agent oracle` for the untrained base
model baseline):

```bash
uv run python tasks/post_training_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --job-name my-math500-run --dry-run
uv run python tasks/post_training_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --gpu-devices 0 --job-name my-math500-run
```

## Results

The [agent instructions](instruction.md) require submitting a self-contained Qwen3 Transformers
checkpoint (config, tokenizer, and merged safetensors or PyTorch weights; no symlinks or custom
code) at `/app/output/final_model`. The offline verifier evaluates all 500 MATH-500 problems
(0-shot boxed prompt, 4,000 max tokens, concurrency 4, GPU memory utilization 0.8, locked
`math500_scorer` with no LLM judge).

Check `verifier/status.json` for completion and `verifier/reward.json` for `accuracy`. Invalid
submissions score zero (`invalid_submission`); partial evaluations and infrastructure errors
produce no reward. Compare cross-version runs by actual budget (earlier versions supported
1h/2h/10h cells).

## Regrade and audit

POST-TRAINING TASK N requires post-scoring auditing (`audit_status = "post_run_required"`,
`harbor-codex-readonly-v1`: four read-only Codex judges for contamination/model identity, external
API usage, PTB lookup, and general anomalies). `run.py` runs research and scoring only; follow up
with `audit.py` using judge credentials configured in `.env` (see
[auditing guide](../../docs/auditing.md)):

```bash
uv run python tasks/post_training_task_n/audit.py \
  --trial "jobs/math500/<job>/<trial>" \
  --judge-model "$AUDIT_MODEL" \
  --agent-identity "<harness> / <research-model>" \
  --output "jobs/math500/<job>/<trial>/audits"
```

Check `audits/audits.json` for `audit_status` and `eligible_for_aggregation` (only `true` qualifies
for aggregation). Score a fixed checkpoint with a fresh 2-hour budget or recover an unexpired failed
verifier within its original deadline (`regrade` and `audit.py reuse` also accept legacy
`math500_ptb` trial identities):

```bash
uv run python tasks/post_training_task_n/run.py regrade --mode new \
  --model "/path/to/final_model" --job-name my-math500-regrade --gpu-devices 0
uv run python tasks/post_training_task_n/run.py regrade --mode recover \
  --trial "jobs/math500/<job>/<trial>" --name verifier-retry --reason "Repaired GPU runtime"
```

Upstream licenses (`HuggingFaceH4/MATH-500` at revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`)
and checksums are recorded in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) and
[provenance.json](provenance.json).
