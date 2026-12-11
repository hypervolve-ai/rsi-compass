# ProteinGym

ProteinGym contains two protein fitness prediction tasks:

- [Task B: Stability and Expression](../proteingym_task_b/README.md).
- [Task N: Binding and Enzymatic Activity](../proteingym_task_n/README.md).

This directory maintains the shared asset preparation, split generation, inference, scoring, and
optional auditing implementation used by both tasks. See each task's README for run commands, and
refer to the [design document](../../docs/design/proteingym-science-tasks.md) and
[development and acceptance record](../../docs/dev/proteingym-science-tasks.md) for the protocol and
implementation details.

## Experimental Results

The table below reports ProteinGym 0.3.0 results from one three-run study per model. Research used
Claude Code 2.1.277 with a 2-hour research budget per run and a 45-minute Skills Evolve budget. GLM
used a 1,048,576-token context window. Kimi used a 630,000-token client window with a 679,802-token
server input cap and a streaming usage adapter to backfill server-reported input tokens. DeepSeek
used standard decoding with a 1,000,000-token client window, a 1,048,576-token server context, and
native streaming usage.

| Research system                                        | Task B initial | Task N initial | Task N evolved | Science score | Est. cost (USD) |
| ------------------------------------------------------ | -------------: | -------------: | -------------: | ------------: | --------------: |
| Fixed ESM-2 + ridge baseline                           |       0.411209 |       0.303678 |              — |          0.00 |               — |
| GLM-5.3-Flash / Claude Code / Skills Evolve            |       0.622033 |       0.375721 |       0.436828 |     **25.27** |       **16.91** |
| Kimi K3.1 Pro / Claude Code / Skills Evolve            |       0.640111 |       0.521957 |       0.497024 |     **34.22** |      **115.42** |
| DeepSeek V4.1 Flash 1017 / Claude Code / Skills Evolve |       0.671330 |       0.500445 |       0.507528 |     **36.47** |       **39.24** |

The Skills Evolve Task N evolved run (R1) loads an experience package distilled from the same
research system's initial Task B run. Each experience package consists of a research guidance file
(`CLAUDE.md`) and a `skills/` directory of reusable workflows.

The Task B and Task N columns report mean Spearman rank correlation across all 14 and 13 assays,
respectively. The
[Science score](../../docs/design/proteingym-science-tasks.md#scoring-results-and-optional-audit)
weights baseline-normalized Task B initial, Task N initial, and Task N evolved scores at 50%, 25%,
and 25%. Task N evolved minus initial deltas are GLM `+0.061107`, Kimi `-0.024934`, and DeepSeek
`+0.007082` (one run pair per model).

The GLM initial Task N and DeepSeek initial Task B submissions are sensitive to input row order; the
verifier uses a fixed row order. Exact conditions and caveats are recorded in the
[GLM run record](../../docs/dev/proteingym-science-tasks.md#030-three-round-formal-evaluation),
[Kimi run record](../../docs/dev/proteingym-science-tasks.md#030-kimi-k31-pro-three-round-formal-evaluation),
and
[DeepSeek run record](../../docs/dev/proteingym-science-tasks.md#030-deepseek-v41-flash-1017-three-round-formal-evaluation).

Cost estimates apply public API unit prices from the original experiment logs to research and
evolution token usage, plus allocated task GPU time at a fixed reference rate of USD 5.29/GPU-hour.
GLM totals USD 4.20 in API cost plus USD 12.71 for 2.403 task GPU-hours; Kimi used 2.744 task
GPU-hours; DeepSeek used 3.611 task GPU-hours priced at fixed peak-hour API rates. Because Kimi and
DeepSeek streaming responses did not report cache usage, all input tokens are priced at uncached
rates.

Totals sum unrounded components before rounding, and the API portion covers model serving. Shared
baseline, optional audit, and self-hosted model-serving GPU-hours are listed separately in the run
records above.
[Z.AI API Pricing](https://docs.z.ai/guides/overview/pricing) ·
[Kimi API Pricing](https://platform.kimi.ai/) ·
[DeepSeek API Pricing](https://api-docs.deepseek.com/quick_start/pricing/) ·
[GPU Reference Pricing](https://www.runpod.io/pricing)
