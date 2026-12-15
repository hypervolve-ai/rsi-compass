# JEV Decision20K (Task B)

The agent trains Valen-0.8B on 20,000 records, starting with a randomly initialized
decision head. It can use VisualDecisionBench (VDB) image and Decision Index (DI) text
validation data to select a checkpoint.

## Run

Use Python 3.12+, uv, Docker Compose and NVIDIA Container Toolkit. The default run uses
one GPU (H100 80 GB reference), 12 CPUs, 150 GiB RAM and 200 GiB of storage. Allow up to 3 hours of
research and 3 hours of scoring. `--hours 1` gives one hour of research and three hours
of scoring.

From the repository root, create `.env` from [the example](../../.env.example) and configure
the [research agent](../../docs/dev/env-configuration.md). Accept the [Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets).
Download the task and training environment once (about 13.03 GB compressed).

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks jev_rsi_task_b --verify
```

The launcher discovers assets in the default cache or on the shared mount. To use a
different cache, set `HYPERVOLVE_ASSETS` before downloading and launching. See
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery) for details.
This example runs Codex on GPU 0.

```bash
uv run python tasks/jev_rsi_task_b/run.py --agent codex --gpu-devices 0 --job-name decision20k
```

## Results

The [agent instructions](instruction.md) specify how to submit a standalone checkpoint
at `/app/output/checkpoints/final`. Public validation scores do not count toward the
final score. The offline verifier scales accuracies by 100 and keeps DI indices as given.

Four hidden tests contribute equally to `two_block_mean`. The scorer averages VDB image
and DI text, averages JevBench and DI vision, then averages both results. The published
Valen-0.8B reference scores **57.435**. Scores from the retired `hypervolve/jev-rsi` use
a different data split and metric.

Find the trial under `jobs/jev_rsi_task_b/decision20k/`. Check `verifier/status.json` for
completion and `verifier/reward.json` for scores. Invalid submissions score zero.
Incomplete evaluations and infrastructure failures produce no reward.

## Required audit

Set `AUDIT_MODEL` in `.env` and authenticate the Codex CLI. Replace the trial path and
research model below and match `--hours` to the run.

```bash
uv run python tasks/jev_rsi_task_b/audit.py \
  --trial "jobs/jev_rsi_task_b/decision20k/<trial>" \
  --hours 3 --agent-identity "codex / <research-model>"
```

Check `audits/audits.json` for the general, contamination and API usage verdicts.
The audit reports flags separately from the objective score.
