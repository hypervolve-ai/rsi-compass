# Scale RSI Bench Development and Operations Guide

This guide covers validating, launching, and regenerating the **38 verified Scale RSI Bench tasks**
across 10 domains from Task Tree v1.4. For architectural decisions and isolation invariants, see
[Scale RSI Bench Integration Design](../design/scale-rsi-bench-integration.md).

## 1. External Task Tree Assets

Heavy assets (`assets/research/`, `assets/test/`, `assets/models/`) and evaluation wrappers
(`eval/{research,test}/`) live in the read-only published Task Tree at
`/hypervolve/share/tasks/scale_rsi_bench/<slug>/` (override per task with
`SCALE_RSI_BENCH_<SLUG>_TREE`). During trial runs, `infra/task_sources.py` hashes read-only
`snapshot: false` sources in parallel and caches verified stable-inode digests in
`~/.cache/rsi-compass/source-digests.sqlite3` (overridable or disabled via
`RSI_SOURCE_DIGEST_CACHE`), while `validate_tasks.py --external` always performs a fresh full
SHA-256 verification.

Validate all 38 task definitions and local wrapper provenance checksums without hashing ~1.1 TB of
model weights:

```bash
uv run python infra/validate_tasks.py tasks/scale_rsi_bench/*/task.toml
```

Verify external Task Tree files against `source-manifests/*.json.gz` on selected smaller tasks:

```bash
uv run python infra/validate_tasks.py --external \
  tasks/scale_rsi_bench/online_feature_scheduling/task.toml \
  tasks/scale_rsi_bench/low_autocorrelation_sequence_search/task.toml \
  tasks/scale_rsi_bench/adaptive_latent_reasoning/task.toml
```

## 2. Launching Tasks (Local Docker or Remote Cluster Backend)

Each task exposes the standard RSI-Compass launcher flags (`--agent`, `--agent-config`, `--model`,
`--base-url`, `--api-key-name`, `--agent-kwarg`, `--env-import-path`, `--env-backend`,
`--env-kwarg`, `--job-name`, `--dry-run`, `--env-file`, and `--gpu-devices` for GPU tasks). Formal
jobs default to `jobs/scale_rsi_bench_<slug>/`.

```bash
# Dry-run with the shared Claude Code preset
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name ofs_dry_run \
  --dry-run

# Launch on a remote cluster backend (CPU gateway for 0-GPU tasks, GPU proxy for GPU tasks)
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --env-file /path/to/.env \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --env-backend infra.cluster_environment:ClusterSandboxEnvironment \
  --env-kwarg "cluster_config=$HOME/.config/rsi-cluster.yaml" \
  --job-name ofs_baseline
```

To verify a task's deterministic baseline end-to-end (`solution/solve.sh` -> Harbor collection ->
independent verifier), pass `--agent oracle`:

```bash
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent oracle \
  --env-backend infra.cluster_environment:ClusterSandboxEnvironment \
  --env-kwarg "cluster_config=$HOME/.config/rsi-cluster.yaml" \
  --job-name ofs_oracle_check
```

## 3. Logical Images and External Services

Each `task.toml` records its dedicated logical image under `[metadata].logical_image`
(`rsibench:<upstream_slug>-claude-v1`, except `adaptive_latent_reasoning` which uses
`rsibench:adaptive-latent-reasoning-claude-v2`). Map logical images to registry tags in your
operator-local `cluster_config` YAML without committing internal registry prefixes or credentials.

Four tasks declare optional external judge/LLM services (`external_services` in Task Tree
`manifest.json`; see `.env.example` for variable names):

- `improve_pdhg`: `PDHG_JUDGE_BASE_URL`, `PDHG_JUDGE_MODEL`, `OPENAI_BASE_URL` (frozen) +
  `PDHG_JUDGE_API_KEY`, `OPENAI_API_KEY` (passthrough).
- `kv_cache_pruning_sglang`: `H2O_JUDGE_BASE_URL`, `H2O_JUDGE_MODEL`, `OPENAI_BASE_URL` (frozen) +
  `H2O_JUDGE_API_KEY`, `OPENAI_API_KEY` (passthrough).
- `legal_retrieval_augmented_reasoning`: `LITELLM_PROXY_API_BASE`, `JUDGE_MODEL` (frozen) +
  `LITELLM_PROXY_API_KEY` (passthrough).
- `llm_hpo_harness`: `LITELLM_PROXY_API_BASE`, `HPO_MODEL` (frozen) + `LITELLM_API_KEY`,
  `HPO_ANTHROPIC_API_KEY` (passthrough).

## 4. Verification Scope

```bash
bash scripts/check.sh changed
uv run --frozen pytest -q tests/test_scale_rsi_tasks.py
```

CPU unit tests verify Harbor schema loading, provenance integrity, exact `HB_TASK_SOURCE_*`
resolution, phase mount isolation, split-model separation, allowlist egress policy handling,
external-service freezing, Dockerfile bootstrap parsing, CLI consistency, English-only hygiene, and
dry-run `JobConfig` validation. They do not substitute for live container or GPU execution.
