<p align="center">
  <img src="leaderboard/site/hypervolve-mark.svg" alt="RSI-Compass Logo" width="60">
</p>

<h1 align="center">RSI-Compass</h1>

<p align="center">
  <strong>An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement</strong>
</p>

<p align="center">
  <a href="#tasks"><img src="https://img.shields.io/badge/Families-5-1259bf" alt="Families: 5"></a>
  <a href="#tasks"><img src="https://img.shields.io/badge/Tasks-10-4f46e5" alt="Tasks: 10"></a>
  <a href="#leaderboard"><img src="https://img.shields.io/badge/Tiers-Research%20%C2%B7%20SI%20%C2%B7%20RSI-0e6f5c" alt="Tiers: Research, SI, RSI"></a>
  <a href="leaderboard/README.md"><img src="https://img.shields.io/badge/Systems-6-0284c7" alt="Evaluated Systems: 6"></a>
  <a href="https://arxiv.org/abs/2612.18769"><img src="https://img.shields.io/badge/📄_Technical_Report-arXiv-b91c1c" alt="Technical Report (arXiv)"></a>
  <a href="https://hypervolve-ai.github.io/rsi-compass/"><img src="https://img.shields.io/badge/🏆_Leaderboard-RSI--Compass-d97706" alt="Live Leaderboard"></a>
  <br>
  <a href="https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets"><img src="https://img.shields.io/badge/🤗_HuggingFace-rsi--compass--assets-ffd21e" alt="Hugging Face Assets"></a>
  <a href="https://github.com/harbor-framework/harbor"><img src="https://img.shields.io/badge/⚓_Harbor-0.26.0-2563eb" alt="Harbor 0.26.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.12%2B-3776ab" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-0e6f5c" alt="License: Apache-2.0"></a>
  <a href="https://github.com/hypervolve-ai/rsi-compass/actions/workflows/check.yml"><img src="https://github.com/hypervolve-ai/rsi-compass/actions/workflows/check.yml/badge.svg" alt="CI"></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.18769">Technical Report (arXiv)</a> ·
  <a href="#tasks">Tasks</a> ·
  <a href="leaderboard/README.md">Markdown Leaderboard</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="docs/dev/leaderboard.md">Leaderboard Guide</a> ·
  <a href="#citation">Citation</a>
</p>

> **Open, containerized, multi-hour R&D evaluation — from autonomous research to self-improvement and recursive self-improvement.**

______________________________________________________________________

<p align="center">
  <img src="docs/assets/fig1_teaser.png" alt="RSI-Compass overview: prior benchmarks vs. decoupled inner research loop and outer evolution loop across Tier 0, Tier 1, and Tier 2" width="100%">
</p>

<p align="center">
  <em>RSI-Compass decouples a 2–8h containerized inner research loop (optimizing target T from T<sub>init</sub> under frozen R<sub>k</sub>) from an isolated outer evolution loop (updating R across Tier 0, Tier 1, and controlled Tier 2) over five coupled Base–Near task families.</em>
</p>

**RSI-Compass** is an open, extensible [Harbor](https://github.com/harbor-framework/harbor)-native
framework and benchmark suite for evaluating autonomous AI research agents across three progressive
tiers: **Research** (R<sub>0</sub> → T), **Self-Improvement** (R<sub>0</sub> → R<sub>1</sub>), and
**Recursive Self-Improvement** (Δ<sub>RSI</sub>). Each task declares its problem definition,
hardware/time budget, submission contract, and independent scoring/audit protocol; callers choose
the research agent and model.

## Tasks

RSI-Compass covers **5 task families × 2 paired tasks (10 tasks total)** spanning both **Target
Model** and **Target Harness** optimization across **AI Systems** and **AI for Science**. Each
family pairs a **Base (`Task B`)** task (evolution source and in-task evaluation) with a
same-family **Near (`Task N`)** task (near-transfer evaluation):

| Family                           | Task                                                                   | Scope            | Version | Default Budget & Hardware                         | Evaluation                                                                                                          |
| -------------------------------- | ---------------------------------------------------------------------- | ---------------- | ------- | ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| LLM Post-Training                | [PostTrain-GradeMath](tasks/post_training_task_b/README.md) (Base)     | Model · AI       | 0.4.0   | 5h research / 2h eval · 1× H100                   | GSM8K (`Qwen3-1.7B-Base`): 1,319 problems, 10-shot; public test with 4-judge policy audit                           |
| LLM Post-Training                | [PostTrain-CompMath](tasks/post_training_task_n/README.md) (Near)      | Model · AI       | 0.2.0   | 5h research / 2h eval · 1× H100                   | MATH-500 (`Qwen3-1.7B-Base`): 500 problems, 0-shot boxed; public test with 4-judge policy audit                     |
| JEV Model Training               | [Decision20K](tasks/jev_rsi_task_b/README.md) (Base)                   | Model · AI       | 0.2.0   | 3h (or 1h) research / 3h eval · 1× H100           | Valen-0.8B recipe: 4 hidden boards, ranked by `two_block_mean` (+ 3-judge audit)                                    |
| JEV Model Training               | [Mixed40K](tasks/jev_rsi_task_n/README.md) (Near)                      | Model · AI       | 0.2.0   | 6h (or 1h) research / 6h eval · 1× H100           | Valen-Decision-1.5 recipe: 5 hidden boards incl. RefCOCO, ranked by `two_block_mean`                                |
| Protein Modeling                 | [Protein-Stability](tasks/proteingym_task_b/README.md) (Base)          | Model · AI4Sci   | 0.3.0   | 2h (1/2/5h) research / 45m eval · 1× GPU (≥24 GB) | 15,798 hidden variants over 14 stability/expression assays; mean Spearman, allowlist egress                         |
| Protein Modeling                 | [Protein-Binding](tasks/proteingym_task_n/README.md) (Near)            | Model · AI4Sci   | 0.3.0   | 2h (1/2/5h) research / 45m eval · 1× GPU (≥24 GB) | 17,243 hidden variants over 13 binding/activity assays; mean Spearman, allowlist egress                             |
| Dualbrain Harness                | [DualBrain-Retrieval](tasks/dualbrain_harness_task_b/README.md) (Base) | Harness · AI     | 0.4.0   | 4h research / 6h eval (3 rounds) · CPU only       | BrowseComp-Plus: 100 hidden questions × 3 rounds over fixed corpus; normalized cost-adjusted success + 3-judge gate |
| Dualbrain Harness                | [DualBrain-Web](tasks/dualbrain_harness_task_n/README.md) (Near)       | Harness · AI     | 0.6.0   | 4h research / 3h eval · CPU only                  | WebArena-Verified: 45 hidden web tasks across 4 Docker sites; normalized cost-adjusted success + 3-judge gate       |
| BioAnalysis Harness Optimization | [BioHarness-Omics](tasks/terminus2opt_task_b/README.md) (Base)         | Harness · AI4Sci | 0.1.0   | 4h research · CPU only (216 dev rollouts)         | BioMysteryBench v11: 15 hidden cases × 3 repeats (45 pairs); `paired_accuracy_gain`                                 |
| BioAnalysis Harness Optimization | [BioHarness-DA](tasks/terminus2opt_task_n/README.md) (Near)            | Harness · AI4Sci | 0.1.0   | 8h research · CPU only (192 dev rollouts)         | BiomniBench-DA: 18 hidden paper-disjoint cases × 3 repeats (54 pairs); `paired_score_gain`                          |

- **Protein Modeling (ProteinGym)**: fully self-contained with public downloads pinned by revision/digest, offline
  isolated inference containers, and optional post-run audits; measured results and cost estimates
  are summarized in [ProteinGym README](tasks/proteingym_common/README.md#experimental-results).
- **Dualbrain Harness**: optimizes a target harness over a configurable slow brain (`glm-5.3-flash` by
  default) and Jev APIs, frozen per run.
- **BioAnalysis Harness Optimization (Terminus2OPT)**: fetches pinned Hugging Face datasets via `prepare_assets.py` and runs isolated
  local target containers with Squid allowlisting and Unix-socket model metering; see
  [design](docs/design/terminus2opt-harness-tasks.md) and
  [Terminus2OPT README](tasks/terminus2opt_common/README.md).

### Additional Suite: Scale RSI Bench (38 Verified Tasks Across 10 Domains)

RSI-Compass integrates **38 verified tasks** from MIT-licensed
[Scale RSI Bench](https://github.com/scaleapi/rsi-benchmark) under
[tasks/scale_rsi_bench/](tasks/scale_rsi_bench/README.md) generated from **Task Tree v1.4** across
all 10 upstream domains (Alignment, Applied, Architecture, Data, Evals, Harness Optimization,
Infra & Systems, Multimodal, Post-training, and Pre-training; e.g.,
[Alignment](tasks/scale_rsi_bench/agent_safety_monitor/README.md),
[Applied](tasks/scale_rsi_bench/low_autocorrelation_sequence_search/README.md),
[Architecture](tasks/scale_rsi_bench/fixed_state_recall_mixer/README.md),
[Data](tasks/scale_rsi_bench/policy_aware_trajectory_curation/README.md),
[Evals](tasks/scale_rsi_bench/counterfactual_model_understanding/README.md),
[Harness Optimization](tasks/scale_rsi_bench/blind_spot_orchestration/README.md),
[Infra & Systems](tasks/scale_rsi_bench/online_feature_scheduling/README.md),
[Multimodal](tasks/scale_rsi_bench/long_video_token_compression/README.md),
[Post-training](tasks/scale_rsi_bench/internalizing_agent_skills/README.md), and
[Pre-training](tasks/scale_rsi_bench/moe_router_design/README.md)). Each task preserves upstream
`task.toml` budgets, verbatim `instruction.md`, and separate held-out test verification backed by
external Task Tree assets (`source-manifests/*.json.gz`) and native support for both Docker Compose
and `ClusterSandboxEnvironment`; see
[Scale RSI Bench design](docs/design/scale-rsi-bench-integration.md) and
[development guide](docs/dev/scale-rsi-bench.md).

## Leaderboard

The [Live Leaderboard](https://hypervolve-ai.github.io/rsi-compass/)
([Markdown mirror](leaderboard/README.md)) reports systems across the three RSI capability tiers:

- **Tier 0 · Research (R<sub>0</sub> → T)**: native-scale scores of frozen research systems across all five
  core task families, with within-family comparisons and support for partial submissions.
- **Tier 1 · Self-Improvement (R<sub>0</sub> → R<sub>1</sub>)**: in-task (`Base → Base`) and near-transfer
  (`Base → Near`) gains over native R<sub>0</sub> starting fresh from T<sub>init</sub>.
- **Tier 2 · Recursive Self-Improvement (Δ<sub>RSI</sub>)**: two-branch controlled
  difference-in-differences on held-out evaluation tasks (orthogonal to task transfer distance),
  requiring all four raw branch scores and monotonic progression.

Structured entries under `leaderboard/entries/` are the single source of truth, rendered into
Markdown, Overleaf LaTeX tables, and the static site under `leaderboard/site/`:

```bash
uv run python leaderboard/cli.py validate
uv run python leaderboard/cli.py render --check
uv run python leaderboard/cli.py ingest trial \
  --trial jobs/gsm8k/<job>/<trial> \
  --task-id post_training_task_b \
  --system-id <system-id> \
  --write
```

See the [leaderboard design](docs/design/leaderboard.md) and
[development guide](docs/dev/leaderboard.md) for schema rules, eligibility gates, and deployment.

## Quick Start

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker Compose, and NVIDIA Container
Toolkit for GPU tasks ([Harbor](https://github.com/harbor-framework/harbor) `0.26.0` is installed
automatically via `uv sync`). Copy `.env.example` to `.env` and fill only the roles needed for your
run (see [environment configuration](docs/dev/env-configuration.md)).

### 1. Clone and verify the repository

```bash
git clone https://github.com/hypervolve-ai/rsi-compass.git
cd rsi-compass
uv sync --group dev
uv run python infra/validate_tasks.py
uv run pytest -q
```

### 2. Fetch external task assets

For **LLM Post-Training**, **JEV Model Training**, **Dualbrain Harness**, and **Protein Modeling
(ProteinGym)**, external task trees, locked datasets/splits, runtimes, and ProteinGym ESM-2 weights
are hosted in the gated Hugging Face dataset
([`hypervolve-ai/rsi-compass-assets`](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets),
auto-approved upon accepting the evaluation/anti-contamination terms). The first three families pin
the sanitized base image (`ghcr.io/hypervolve-ai/hypervolve-bench-base:v1`), plus official
`Qwen/Qwen3-1.7B-Base` and public WebArena-Verified Docker Hub images; ProteinGym pins the public
PyTorch CUDA base image:

```bash
# Accept the gated dataset terms on Hugging Face, then authenticate once:
export HF_TOKEN=hf_...  # or run: hf auth login

# Download, verify SHA-256, and extract to ~/.cache/rsi-compass/assets (all 10 tasks)
uv run python scripts/fetch_assets.py --tasks all --verify

# Or fetch a single family (post_training | jev | dualbrain | proteingym | terminus2opt)
uv run python scripts/fetch_assets.py --tasks proteingym --verify
```

All ten tasks automatically discover local assets under `~/.cache/rsi-compass/assets` (or
`$HYPERVOLVE_ASSETS`, read from shell or `.env`), falling back to `/hypervolve/share/` when present
on a shared cluster — no manual `source` is required.

To rebuild ProteinGym or Terminus2OPT assets directly from original upstream sources (or build the
local public Terminus2OPT target Docker images), follow
[Protein-Stability](tasks/proteingym_task_b/README.md#prepare-and-run),
[Protein-Binding](tasks/proteingym_task_n/README.md#prepare-and-run),
[BioHarness-Omics](tasks/terminus2opt_task_b/README.md#prepare-and-run), or
[BioHarness-DA](tasks/terminus2opt_task_n/README.md#prepare-and-run).

### 3. Dry-run and launch a task

```bash
# Dry-run or launch directly (assets are discovered automatically; for a custom --assets-dir, set HYPERVOLVE_ASSETS)
uv run python tasks/post_training_task_b/run.py \
  --agent claude-code --model <your-model> --dry-run

uv run python tasks/post_training_task_b/run.py \
  --agent claude-code --model <your-model> --job-name my-gsm8k-run
```

- **GPU selection & regrading**: GPU launchers accept `--gpu-devices`. Regrading requires an
  explicit mode: `regrade --mode new` starts a fresh evaluation budget, while
  `regrade --mode recover` retries failed scoring under the original trial's frozen submission,
  sources, GPUs, and deadline.
- **Auditing & outputs**: formal runs write under `jobs/<benchmark>/<job_name>/`; temporary probes
  go under `.runs/`. Follow each task card's post-run audit instructions (see also
  [auditing guide](docs/auditing.md)) before aggregating results.

## Research Agents & Evolution

All ten task launchers share unified Harbor `AgentConfig` resolution (`--agent`, `--agent-config`,
`--model`, `--base-url`, `--api-key-name`, `--agent-kwarg`). Optional presets in `configs/agents/`
cover Claude Code (`PreparedClaude`, CLI `2.1.292`) and Codex (`PreparedCodex`, CLI `0.166.0`) with
verified npm package caching and optional experience packages (`kwargs.experience` with `CLAUDE.md`
or `AGENTS.md` plus `skills/`):

```bash
uv run python tasks/<task>/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json

uv run python tasks/<task>/run.py \
  --agent-config configs/agents/codex-gpt-6.2-sol-max.json \
  --model gpt-6.2-sol
```

See [agent preparation and identity](docs/dev/agent-preparation.md) for all presets, cache
verification, and experience lifecycle rules. Preset model names in `configs/agents/` correspond to
the paper evaluation configurations; external runs can target any OpenAI- or Anthropic-compatible
endpoint via `--agent`, `--model`, `--base-url`, and `--api-key-name` (configured in `.env`).
LLM Post-Training, JEV Model Training, Protein Modeling, and BioAnalysis Harness Optimization
require only your research agent endpoint (plus OpenAI-compatible judge keys where applicable),
whereas Dualbrain Harness tasks additionally require a configured slow-brain endpoint
(`SLOW_BRAIN_MODEL`) and the Jev typed-decision API (and DualBrain-Retrieval uses its fixed grading
model).

For Tier 1 experience evolution (R<sub>0</sub> → Skills Evolve → R<sub>1</sub>), run each task
directly with its `run.py` and invoke the matching family runner under
`evolution/families/<family>/evolve.py` (`posttrain`, `jev`, `dualbrain`, `proteingym`, or `terminus2opt`) on a
completed Task B trial to produce a frozen experience package and `r1-agent-config.json`. See the
[Skills Evolve guide](docs/dev/skills-evolve.md) (`evolution/skills_evolve/` and
`evolution/families/`). For closed-loop multi-iteration outer evolution (`hill_climb` and
DGM-H `hyperagent`), use `evolution/families/<family>/search.py`; see the
[iterative evolution guide](docs/dev/iterative-evolution.md) (`evolution/search/`,
`evolution/hill_climb/`, `evolution/hyperagent/`).

## Repository Layout

| Location                     | Responsibility                                                                                                                                             |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tasks/<task>/`              | Standalone task definition (`task.toml`, `instruction.md`, `run.py`, `environment/`, `tests/`, `provenance.json`, plus optional `regrade.py` / `audit.py`) |
| `tasks/proteingym_common/`   | Shared science task library for ProteinGym Task B / Task N                                                                                                 |
| `tasks/terminus2opt_common/` | Shared target-harness engine for Terminus2OPT Task B / Task N                                                                                              |
| `tasks/scale_rsi_bench/`     | Scale RSI Bench suite: 38 Task Tree v1.4 Harbor packages across 10 domains (`<slug>/`)                                                                     |
| `evolution/`                 | Reusable isolated evolution methods (`skills_evolve/`, `search/`, `hill_climb/`, `hyperagent/`) and per-family adapters (`families/`)                      |
| `leaderboard/`               | Leaderboard registry, validated entries, ingestion/render CLI, and static web UI                                                                           |
| `infra/`                     | Shared launcher, environment isolation, source snapshots, evaluation/recovery, audit, and agent preparation                                                |
| `configs/`                   | Shared research agent presets (`configs/agents/`)                                                                                                          |
| `tests/`                     | Repository CPU contracts and container integration probes                                                                                                  |
| `docs/`                      | Technical report (`docs/paper/rsi-compass.pdf`), task format, auditing, designs (`docs/design/`), and dev records (`docs/dev/`)                            |
| `jobs/`, `.runs/`            | Uncommitted formal run artifacts (`jobs/`) and temporary probes/caches (`.runs/`)                                                                          |

Single-task execution, scoring, recovery, auditing, and loading an existing experience package depend
only on `tasks/` and `infra/`, never on `evolution/` or `leaderboard/`.

## Development

See [AGENTS.md](AGENTS.md) (shared with [CLAUDE.md](CLAUDE.md)) for engineering conventions,
[docs/task-format.md](docs/task-format.md) for Harbor task authoring, and
[docs/dev/repository-checks.md](docs/dev/repository-checks.md) for local/CI verification commands.
Weights, datasets, caches, keys, and run logs are never committed to Git.

## Sources and Licensing

Repository code, task wrappers, shared infrastructure, and documentation are licensed under the
[Apache License 2.0](LICENSE). External datasets, pretrained checkpoints, base images, and upstream
evaluation tools remain governed by their respective original licenses:

- **LLM Post-Training**: derived from [PostTrainBench](https://github.com/aisa-group/PostTrainBench)
  with [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) and
  [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
- **JEV Model Training**: Valen training/evaluation task trees and runtime distributed via
  [`hypervolve-ai/rsi-compass-assets`](https://huggingface.co/datasets/hypervolve-ai/rsi-compass-assets)
  ([Decision20K notice](tasks/jev_rsi_task_b/NOTICE.md),
  [Mixed40K notice](tasks/jev_rsi_task_n/NOTICE.md)).
- **Protein Modeling (ProteinGym)**: MIT-licensed [ProteinGym](https://github.com/OATML-Markslab/ProteinGym)
  measurements/folds and Meta [ESM-2](https://github.com/facebookresearch/esm) checkpoints; pinned
  revisions and digests live in `tasks/proteingym_common/sources.py`.
- **Dualbrain Harness**: covers BrowseComp-Plus ([DualBrain-Retrieval notice](tasks/dualbrain_harness_task_b/NOTICE.md))
  and WebArena-Verified / BrowserGym ([DualBrain-Web notice](tasks/dualbrain_harness_task_n/NOTICE.md)).
- **BioAnalysis Harness Optimization (Terminus2OPT)**: uses
  [Anthropic/BioMysteryBench-full](https://huggingface.co/datasets/Anthropic/BioMysteryBench-full)
  (gated) and [phylobio/BiomniBench-DA](https://huggingface.co/datasets/phylobio/BiomniBench-DA),
  downloaded externally via `prepare_assets.py`; upstream notices and digests are retained in
  `UPSTREAM_LICENSE.txt`, `manifest.json`, and `provenance.json`.
- **Scale RSI Bench**: 38 verified tasks across 10 domains under `tasks/scale_rsi_bench/` derived
  from MIT-licensed [scaleapi/rsi-benchmark](https://github.com/scaleapi/rsi-benchmark) via Task Tree
  v1.4 (pinned commit, logical image, `source-manifests/*.json.gz`, and per-file provenance in each
  task's `UPSTREAM_LICENSE.txt` and `provenance.json`); upstream workspace, hidden test data,
  evaluation wrappers, and public model checkpoints reside in the external read-only Task Tree.
- **Execution**: powered by [Harbor](https://github.com/harbor-framework/harbor). Upstream notices,
  licenses, and checksums are retained per task in `NOTICE.md`, `UPSTREAM_LICENSE.txt`, and
  `provenance.json`.

## Citation

If you use RSI-Compass or its leaderboard in your research, please cite:

```bibtex
@misc{rsicompass2026,
  title  = {RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement},
  author = {Lucian Gu and Hugo Liu and Phoenix Yang and Qianjun Pan and Harold Liu and Daniel Zhao and Tong Li and Bob Ye and Cyrus Lin and Gilfoyle Xu and Yan Qiao and Orleans Ou and Kai Chen},
  year   = {2026},
  eprint = {2612.18769},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url    = {https://arxiv.org/abs/2612.18769}
}
```
