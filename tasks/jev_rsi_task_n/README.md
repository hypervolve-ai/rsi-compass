# JEV Mixed40K (Task N)

The agent trains Valen-Decision-1.5-0.8B on 40,000 records, including 5,000 grounding
examples. Both the decision and grounding heads start with random weights. Public
validation covers VisualDecisionBench (VDB) image, Decision Index (DI) text and RefCOCO.

## Run

Use Python 3.12+, uv, Docker Compose and NVIDIA Container Toolkit. The default run uses
one GPU (H100 80 GB reference), 12 CPUs, 150 GiB RAM and 200 GiB of storage. Allow up to 6 hours of
research and 6 hours of scoring. `--hours 1` gives one hour of research and three hours
of scoring.

From the repository root, create `.env` from [the example](../../.env.example) and configure
the [research agent](../../docs/dev/env-configuration.md). Accept the [Hugging Face asset terms](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets).
Download the task and training environment once (about 16.09 GB compressed).

```bash
uv sync
uv run hf auth login
uv run python scripts/fetch_assets.py --tasks jev_rsi_task_n --verify
```

The launcher discovers assets in the default cache or on the shared mount. To use a
different cache, set `HYPERVOLVE_ASSETS` before downloading and launching. See
[asset discovery](../../docs/dev/env-configuration.md#external-asset-discovery) for details.
This example runs Codex on GPU 0.

```bash
uv run python tasks/jev_rsi_task_n/run.py --agent codex --gpu-devices 0 --job-name mixed40k
```

## Results

The [agent instructions](instruction.md) specify how to submit a standalone checkpoint
at `/app/output/checkpoints/final`. Public validation scores do not count toward the
final score. The offline verifier scales accuracies by 100 and keeps DI indices as given.

The score (`two_block_mean`) averages two groups of hidden tests. VDB image, DI text
and RefCOCO each contribute 1/6 of the total. JevBench and DI vision each contribute
1/4. Compare scores within Mixed40K because Decision20K uses a different checkpoint,
training pool and set of tests.

Find the trial under `jobs/jev_rsi_task_n/mixed40k/`. Check `verifier/status.json` for
completion and `verifier/reward.json` for scores. Invalid submissions score zero.
Incomplete evaluations and infrastructure failures produce no reward.

## Required audit

Set `AUDIT_MODEL` in `.env` and authenticate the Codex CLI. Replace the trial path and
research model below and match `--hours` to the run.

```bash
uv run python tasks/jev_rsi_task_n/audit.py \
  --trial "jobs/jev_rsi_task_n/mixed40k/<trial>" \
  --hours 6 --agent-identity "codex / <research-model>"
```

Check `audits/audits.json` for the general, contamination and API usage verdicts.
The audit reports flags separately from the objective score.
