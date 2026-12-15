# TERMINUS2OPT TASK B — BMB-B1-Fast40 (BioMysteryBench v11)

Task version **0.1.0** (`hypervolve/terminus2opt-task-b`). An autonomous research system optimizes the **Recovering Terminus 2** target
agent harness (`seed_sha256 = 5371c28c`) for `glm-5.3-flash` (`reasoning_effort="max"`) on a
screened all-5-modality subset of BioMysteryBench v11, and is scored by an independent verifier on
15 held-out problems × 3 repeats (45 paired evaluations) using the locked `gpt-5.6-terra` rubric
grader.

Companion OOD task: [TERMINUS2OPT TASK N](../terminus2opt_task_n/README.md). Combined reference
results live in [Terminus2OPT overview & results](../terminus2opt_common/README.md).

| Property         | Contract                                                                                   |
| ---------------- | ------------------------------------------------------------------------------------------ |
| Benchmark        | `BMB-B1-Fast40` (BioMysteryBench v11, roster `B1-Fast40-1.0`, 11 biosafety cases excluded) |
| Seed harness     | Recovering Terminus 2 (`seed_sha256 = 5371c28c`)                                           |
| Target model     | `glm-5.3-flash` (`reasoning_effort="max"`), enforced by host-side metered proxy            |
| Research budget  | 4 hours (`14,400s`), 0 GPU, unified **216 Dev rollouts** (18 Dev cases × 2 repeats)        |
| Per-case budget  | `2,400s` (40 min) and `200` Chat Completions requests per trial                            |
| Held-out scoring | 15 hidden Val cases × 3 repeats (**45 pairs**), `gpt-5.6-terra` (`4b7edeec`)               |
| Primary metric   | `paired_accuracy_gain` (maximize), with 95% case-clustered paired bootstrap CI             |
| Target network   | Isolated internal Docker network + Squid **14-domain** bioinformatics allowlist            |
| Outer containers | No Docker socket, no `NET_ADMIN`, no privileged mode; host exchange RPC only               |

## Prepare and run

No benchmark questions, rubrics, or data archives are committed to Git. `prepare_assets.py`
downloads only the 33 screened cases from the pinned `Anthropic/BioMysteryBench-full` revision
(`b5a889c4757214ec9a6ade876b734f920a7799db`, gated — requires accepting Anthropic's Hugging Face
terms and setting `HF_TOKEN`) or ingests an existing local mirror via `--from-local` into
`~/.cache/rsi-compass/assets/tasks/Terminus2OPT/bmb_b1_fast40` (or `$HYPERVOLVE_ASSETS` /
`$TERMINUS2OPT_TASK_B_ASSETS`), verifies every archive SHA-256 against `manifest.json`, and builds
the local public target Docker image. On shared clusters with
`/hypervolve/share/tasks/Terminus2OPT/bmb_b1_fast40`, read paths auto-discover the shared tree
without copying (you still build or pull the local target Docker image once).

```bash
uv sync --group dev

# 1a. Fastest: fetch pre-packaged assets from hypervolve-ai/rsi-compass-assets
uv run python scripts/fetch_assets.py --tasks terminus2opt_task_b --verify
#     and build the local public target image (reusing the fetched assets):
docker build -t hypervolve-terminus2opt-task-b-target:v1 tasks/terminus2opt_task_b/target

# 1b. Or prepare directly from upstream Hugging Face and build the target image:
export HF_TOKEN=...
uv run python tasks/terminus2opt_task_b/prepare_assets.py
# Or ingest & verify from an existing local mirror / task tree:
# uv run python tasks/terminus2opt_task_b/prepare_assets.py --from-local /path/to/local/biomysterybench

# 2. Configure host-side API endpoints in .env (or shell):
#    TARGET_BASE_URL / TARGET_API_KEY (or OPENAI_BASE_URL / OPENAI_API_KEY)
#    JUDGE_BASE_URL / JUDGE_API_KEY (defaults to TARGET_*)
uv run python tasks/terminus2opt_task_b/run.py --check-inputs

# 3. Optional: pre-build a SHA-256-locked Dev Seed cache (0s Seed lookup in research)
uv run python tasks/terminus2opt_task_b/run.py --build-seed-cache .runs/terminus2opt-b-seed-dev

# 4. Dry-run and launch 4-hour research run
uv run python tasks/terminus2opt_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name t2opt-b-glm53-4h --dry-run
uv run python tasks/terminus2opt_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --seed-dev-cache .runs/terminus2opt-b-seed-dev \
  --job-name t2opt-b-glm53-4h
```

Score any fixed harness directory directly on the held-out 15 × 3 validation split:

```bash
uv run python tasks/terminus2opt_task_b/regrade.py \
  --mode new --harness /path/to/harness --job-name regrade-check
```

## Data visibility and licensing

- Validation problems (`val_problems.csv`) and validation archives live under `<assets>/evaluate/`,
  outside the repository and every Docker build context, and are never exposed to the research
  container.
- Static anti-leak validation rejects benchmark case identifiers (`hb###` and all 79 screened IDs)
  and judge/rubric references before dispatching any trial.
- Upstream terms and notices are preserved in [UPSTREAM_LICENSE.txt](UPSTREAM_LICENSE.txt) and
  `tasks/terminus2opt_common/vendor/seed/HARBOR-LICENSE.txt`.
