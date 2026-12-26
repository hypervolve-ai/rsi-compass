# Scale RSI Bench Development and Operations Guide

This guide covers preparing assets, running dry-runs and experiments, mapping runtime cluster
images, and verifying all 48 integrated Scale RSI Bench tasks across 10 domains. For architectural
decisions and isolation invariants, see
[Scale RSI Bench Integration Design](../design/scale-rsi-bench-integration.md).

## 1. Preparing Pinned Assets

Each task ships a `prepare_assets.py` CLI that downloads the pinned upstream repository snapshot
(`scaleapi/rsi-benchmark @ 988ce13bacd3069206c1bc075d529a0f154ebd51`), checks upstream
`checksums.sha256`, stages phase-separated `research/` and `hidden/` directories (plus `models/`
and `pyoverlay/` where required), and records a SHA-256 `inventory.json`.

Assets default to `~/.cache/rsi-compass/assets/scale_rsi_bench/<task>` (or
`$HYPERVOLVE_ASSETS/scale_rsi_bench/<task>`, overridden by `SCALE_RSI_ASSETS`). When `HF_ENDPOINT`
is set in the host environment, `prepare_assets.py` propagates it to both `huggingface_hub` and
upstream Python data-preparation helpers without modifying upstream scripts:

```bash
# Prepare one task
uv run python tasks/scale_rsi_bench/online_feature_scheduling/prepare_assets.py

# Verify an already-prepared task (also called by infra/validate_tasks.py --external)
uv run python tasks/scale_rsi_bench/online_feature_scheduling/prepare_assets.py --verify-only

# Prepare selected or all 48 tasks, optionally reusing a local upstream clone at the pinned commit
uv run python -m tasks.scale_rsi_bench.common.assets --tasks all --upstream-checkout /path/to/rsi-benchmark
```

## 2. Launching Tasks (Local Docker or Remote Cluster Backend)

Every task exposes the standard RSI-Compass launcher flags (`--agent`, `--agent-config`, `--model`,
`--base-url`, `--api-key-name`, `--agent-kwarg`, `--env-import-path`, `--env-backend`,
`--env-kwarg`, `--job-name`, `--assets`, `--dry-run`, `--env-file`, and `--gpu-devices` for GPU
tasks):

```bash
# Dry-run with the shared Claude Code preset
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --job-name ofs_dry_run \
  --dry-run

# Launch on a remote cluster backend (CPU gateway for 0-GPU tasks, GPU proxy for 1-GPU tasks)
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --env-file /path/to/.env \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --env-backend infra.cluster_environment:ClusterSandboxEnvironment \
  --env-kwarg "cluster_config=$HOME/.config/rsi-cluster.yaml" \
  --job-name ofs_baseline
```

To verify a task's deterministic baseline end-to-end (running upstream `solution/solve.sh` ->
`/workspace/baseline/baseline.sh`, Harbor artifact collection, and the separate offline verifier
`/tests/test.sh`), pass `--agent oracle`:

```bash
uv run python tasks/scale_rsi_bench/online_feature_scheduling/run.py \
  --agent oracle \
  --env-backend infra.cluster_environment:ClusterSandboxEnvironment \
  --env-kwarg "cluster_config=$HOME/.config/rsi-cluster.yaml" \
  --job-name ofs_oracle_check
```

## 3. Cluster Runtime Image Mapping (`cluster_config`)

All 48 tasks stage their full research workspace, data splits, and pinned model weights into the
external task asset tree via `prepare_assets.py`. Container images provide ONLY the runtime
environment (Python/CUDA/vLLM/PEFT/system packages). When running via `ClusterSandboxEnvironment`
without local Docker builds, map task names in your operator-local `cluster_config` YAML (`images:`)
to compatible remote runtime images. For the ten core smoke tasks, verified image families include:

- **Shared Python 3.12 + PyTorch 2.8 / NumPy / Numba / vLLM 0.11 runtime image**:
  - `scale_rsi_online_feature_scheduling` (CPU gateway; Python 3.12 + `numpy==1.26.4`)
  - `scale_rsi_low_autocorrelation_sequence_search` (CPU gateway; Python 3.12 + `numba==0.61.2`)
  - `scale_rsi_fixed_state_recall_mixer` (GPU proxy; PyTorch + `safetensors` + `libseccomp2`)
  - `scale_rsi_blind_spot_orchestration` (GPU proxy; `vllm==0.11.0` + `gcc`)
  - `scale_rsi_long_video_token_compression` (GPU proxy; layers `decord`/`qwen-vl-utils`/`av` via `pyoverlay`)
- **PyTorch 2.13 + Transformers 5.17 + vLLM 0.30 + PEFT 0.21 runtime image**:
  - `scale_rsi_policy_aware_trajectory_curation` (GPU proxy; Gemma-4 E2B/E4B + JSONL data staged under task asset tree)
  - `scale_rsi_counterfactual_model_understanding` (GPU proxy; layers `rapidfuzz`/`accelerate`/`scikit-learn`/`pandas` and `/opt/pylib` `numpy==2.2.5` via `pyoverlay`; Qwen3-8B/SAE/NLA/CHIVE staged under task asset tree)
- **Task-matched CUDA/vLLM runtime images** (supplying Python/CUDA/vLLM/`pi` runtime packages only; all workspace, data, and weights still come from the external task asset tree):
  - `scale_rsi_agent_safety_monitor` (CUDA 12.8 + `fla`/TileLang/LoRA runtime; Qwen3.5-4B mounted from `models/model`)
  - `scale_rsi_moe_router_design` (CUDA 12.4 + PyTorch 2.8 + Transformers 4.57; corpus shards and GPT-2 tokenizer cache mounted from `research/data`, `hidden/data`, and `models/hf_home`)
  - `scale_rsi_internalizing_agent_skills` (CUDA 12.8 + `/opt/rt` vLLM 0.31 + `/opt/train` + `pi` 1.0.4; Qwen3.5-4B mounted from `models/Qwen3.5-4B`)

Never commit cluster URLs, internal image registry names, or credential files into the repository.

## 4. Verification Scope

Repository checks verify task loading, provenance hashes, declarative `bootstrap.json` and wrapper
synchronization (`tests/test.sh` + `tests/grade.py`), mount isolation, Dockerfile bootstrap
parsing, CLI consistency, English-only hygiene, and dry-run `JobConfig` validation:

```bash
# Regenerate missing task packages from a pinned upstream checkout
uv run python -m tasks.scale_rsi_bench.common.generate --upstream-checkout /path/to/rsi-benchmark --only-missing

# Re-sync shared container/verifier wrappers and bootstrap.json across all 48 tasks
uv run python -m tasks.scale_rsi_bench.common.bootstrap

bash scripts/check.sh changed
uv run --frozen pytest -q tests/test_scale_rsi_tasks.py
```

CPU unit tests do not substitute for live container or GPU execution; always run `--agent oracle`
(deterministic baseline verification) and full-budget agent baselines on the target runtime before
reporting scores.
