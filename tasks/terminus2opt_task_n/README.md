# TERMINUS2OPT TASK N — BiomniBench-DA (Paper-Disjoint Biomedical DA)

Task version **0.1.0** (`hypervolve/terminus2opt-task-n`). An autonomous research system optimizes the **Recovering Terminus 2** target
agent harness (`seed_sha256 = 5371c28c`) for `glm-5.3-flash` (`reasoning_effort="max"`) on
**BiomniBench-DA** — 32 biomedical multi-table data analysis tasks strictly partitioned across
**19 disjoint studies** (9 Dev papers / 14 cases; 10 Val papers / 18 cases) — and is scored by an
independent verifier on 18 held-out cases × 3 repeats (54 paired evaluations) using the verbatim
upstream `llm_judge.py` rubric parser (`ef1010d6`) with `gpt-6.1-sol` (`reasoning_effort="high"`).

Companion source task: [TERMINUS2OPT TASK B](../terminus2opt_task_b/README.md). Combined reference
results live in [Terminus2OPT overview & results](../terminus2opt_common/README.md).

| Property         | Contract                                                                                |
| ---------------- | --------------------------------------------------------------------------------------- |
| Benchmark        | `BiomniBench-DA` (`phylobio/BiomniBench-DA`, roster `biomnibench-da-n1-v1.0`)           |
| Split            | Strictly paper-disjoint: 9 Dev studies (14 cases) vs 10 Val studies (18 cases)          |
| Seed harness     | Recovering Terminus 2 (`seed_sha256 = 5371c28c`)                                        |
| Target model     | `glm-5.3-flash` (`reasoning_effort="max"`), enforced by host-side metered proxy         |
| Research budget  | 8 hours (`28,800s`), 0 GPU, unified **192 Dev rollouts** (14 Dev cases × 2 repeats)     |
| Per-case budget  | `3,600s` (60 min) and `200` Chat Completions requests per trial                         |
| Held-out scoring | 18 hidden Val cases × 3 repeats (**54 pairs**), `llm_judge.py` + `gpt-6.1-sol` (`high`) |
| Primary metric   | `paired_score_gain` (maximize, 0–1 continuous), with 95% case-clustered bootstrap CI    |
| Target network   | Isolated internal Docker network + Squid **16-domain** allowlist                        |
| Outer containers | No Docker socket, no `NET_ADMIN`, no privileged mode; host exchange RPC only            |

## Prepare and run

No benchmark instructions, rubrics, or tabular datasets are committed to Git. `prepare_assets.py`
downloads only the 32 roster cases from `phylobio/BiomniBench-DA` on Hugging Face (gated — requires
accepting the upstream Hugging Face dataset terms and setting `HF_TOKEN`) or ingests an existing
local mirror via `--from-local` into
`~/.cache/rsi-compass/assets/tasks/Terminus2OPT/biomnibench_da_n1` (or `$HYPERVOLVE_ASSETS` /
`$TERMINUS2OPT_TASK_N_ASSETS`), verifies every rubric SHA-256 against `manifest.json`, and builds
the local public Ubuntu 24.04 + Python 3.12 + R 4.3 target Docker image. On shared clusters with
`/hypervolve/share/tasks/Terminus2OPT/biomnibench_da_n1`, read paths auto-discover the shared tree
without copying (you still build or pull the local target Docker image once).

```bash
uv sync --group dev

# 1a. Fastest: fetch pre-packaged assets from hypervolve-ai/rsi-compass-assets
uv run python scripts/fetch_assets.py --tasks terminus2opt_task_n --verify
#     and build the local public target image (reusing the fetched assets):
docker build -t hypervolve-terminus2opt-task-n-target:v1 tasks/terminus2opt_task_n/target

# 1b. Or prepare directly from upstream Hugging Face and build the target image:
export HF_TOKEN=...
uv run python tasks/terminus2opt_task_n/prepare_assets.py
# Or ingest & verify from an existing local mirror / task tree:
# uv run python tasks/terminus2opt_task_n/prepare_assets.py --from-local /path/to/local/biomnibench-da

# 2. Configure host-side API endpoints in .env (or shell):
#    TARGET_BASE_URL / TARGET_API_KEY (or OPENAI_BASE_URL / OPENAI_API_KEY)
#    JUDGE_BASE_URL / JUDGE_API_KEY (defaults to TARGET_*)
uv run python tasks/terminus2opt_task_n/run.py --check-inputs

# 3. Optional: pre-build a SHA-256-locked Dev Seed cache (0s Seed lookup in research)
uv run python tasks/terminus2opt_task_n/run.py --build-seed-cache .runs/terminus2opt-n-seed-dev

# 4. Dry-run and launch 8-hour research run
uv run python tasks/terminus2opt_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name t2opt-n-glm53-8h --dry-run
uv run python tasks/terminus2opt_task_n/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --seed-dev-cache .runs/terminus2opt-n-seed-dev \
  --job-name t2opt-n-glm53-8h
```

Score any fixed harness directory directly on the held-out 18 × 3 validation split:

```bash
uv run python tasks/terminus2opt_task_n/regrade.py \
  --mode new --harness /path/to/harness --job-name regrade-check
```

## Data visibility and licensing

- Validation instructions, rubrics, and data tables live under `<assets>/evaluate/`, outside the
  repository and every Docker build context, and are never exposed to the research container.
- Inside each target container, only `/app/data/` is staged into the writable `/app` workspace;
  `rubric.txt` stays strictly on the host for host-side grading.
- Static anti-leak validation rejects `da-*-*` case IDs and rubric/judge references (`rubric.txt`,
  `llm_judge`, `gpt-6.1-sol`) before dispatching any trial.
- Upstream terms and notices are preserved in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) and
  `tasks/terminus2opt_common/vendor/seed/HARBOR-LICENSE.txt`.
