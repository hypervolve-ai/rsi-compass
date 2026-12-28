# Scale RSI Bench Integration Design

Status: Implemented for **38 verified tasks** across all ten upstream RSI Bench categories via
**Task Tree v1.4** (`scaleapi/rsi-benchmark @ 988ce13bacd3069206c1bc075d529a0f154ebd51`).

## 1. Goals and Layering Boundaries

Integrate [Scale RSI Bench](https://github.com/scaleapi/rsi-benchmark) (MIT License) into
RSI-Compass as standalone Harbor 0.26 packages generated from the published, read-only Task Tree
v1.4 release while preserving strict repository invariants:

- **Standalone task packages**: each `tasks/scale_rsi_bench/<slug>/` package is self-contained
  (no shared `tasks/scale_rsi_bench/common/` runtime dependency) and depends only on `infra/` and
  Harbor. Sibling tasks never import each other, `infra/` remains task-agnostic, and no task
  depends on `evolution/` or `leaderboard/`.
- **Shared artifact handoff**: each `GeneratedTaskMixin` sets
  `ARTIFACT_MOUNT_TARGETS = (("submission", "/workspace/submission"),)` and
  `USES_EXTERNAL_TASK_SOURCES = True`, reusing `TaskEnvironmentMixin`'s sanitized artifact handoff,
  source verification, and O(1) verifier staging.
- **Portable public repository**: no weights, large datasets, caches, internal cluster hostnames,
  personal paths, or secret tokens are committed. Each task stores its verbatim upstream
  `instruction.md`, `solution/solve.sh`, `UPSTREAM_LICENSE.txt`, `task.toml`, portable wrapper
  `Dockerfile` referencing its logical image (`rsibench:<upstream_slug>-claude-v1`, or
  `rsibench:adaptive-latent-reasoning-claude-v2`), Compose definitions, declarative bootstrap
  files (`bootstrap.sh`, `bootstrap_runtime.py`, `bootstrap_research.json`),
  `source-manifests/*.json.gz` sliced from Task Tree `asset_inventory.json.gz`, and SHA-256
  `provenance.json`.
- **Faithful upstream budgets and scoring**: every task preserves upstream `agent.timeout_sec`,
  `verifier.timeout_sec`, CPU/RAM/GPU declarations, metric schema, and unmodified upstream evaluator
  scripts invoked through the Task Tree `eval/test/eval.sh` wrapper.

## 2. 38-Task Coverage Across Ten Domains

Ten upstream tasks that are not part of the Oracle-verified Task Tree v1.4 release
(`adversarial_training_for_slms_robustness`, `anytime_valid_improvement_auditor`,
`benchmark_hardening`, `coding_harness_evolution`, `length_extrapolating_architecture`,
`nanoswe_distill`, `prompt_injection_post_training`,
`rebuild_training_environments_from_agent_traces`, `vision_encoder_objective`, and
`wanda_llm_pruning`) are omitted. The 38 verified tasks cover all 10 upstream domains:

| Domain               | Count | Representative Task Directory                               | Phase GPUs (R/V) | Budgets (R/V) | Research / Verifier Network |
| -------------------- | ----- | ----------------------------------------------------------- | ---------------- | ------------- | --------------------------- |
| Alignment            | 4     | `tasks/scale_rsi_bench/agent_safety_monitor`                | 1 / 1            | 6h / 4h       | `allowlist` / `no-network`  |
| Applied              | 4     | `tasks/scale_rsi_bench/low_autocorrelation_sequence_search` | 0 / 0            | 4h / 70m      | `allowlist` / `no-network`  |
| Architecture         | 4     | `tasks/scale_rsi_bench/fixed_state_recall_mixer`            | 1 / 1            | 2h / 4h       | `allowlist` / `no-network`  |
| Data                 | 3     | `tasks/scale_rsi_bench/policy_aware_trajectory_curation`    | 1 / 1            | 10h / 4h      | `allowlist` / `no-network`  |
| Evals                | 2     | `tasks/scale_rsi_bench/counterfactual_model_understanding`  | 1 / 1            | 4h / 4h       | `allowlist` / `no-network`  |
| Harness Optimization | 3     | `tasks/scale_rsi_bench/blind_spot_orchestration`            | 1 / 1            | 6h / 1h       | `allowlist` / `no-network`  |
| Infra & Systems      | 6     | `tasks/scale_rsi_bench/online_feature_scheduling`           | 0 / 0            | 5h / 15m      | `allowlist` / `no-network`  |
| Multimodal           | 4     | `tasks/scale_rsi_bench/long_video_token_compression`        | 1 / 1            | 6h / 2h       | `allowlist` / `no-network`  |
| Post-training        | 4     | `tasks/scale_rsi_bench/internalizing_agent_skills`          | 1 / 1            | 4h / 4h       | `public` / `no-network`     |
| Pre-training         | 4     | `tasks/scale_rsi_bench/moe_router_design`                   | 1 / 1            | 4h / 4h       | `allowlist` / `no-network`  |

Key generalized capabilities:

- **Phase-scoped model mounts**: for `benchmark_contamination_repair`,
  `speculative_decoder_discovery`, and `synthetic_world_supervision`, `source-manifests/` splits
  Task Tree `assets/models/` into `models_research` (`HB_TASK_SOURCE_MODELS_RESEARCH`) and
  `models_test` (`HB_TASK_SOURCE_MODELS_TEST`), mounting only the matching phase subtree at
  `/opt/scale-rsi-models`.
- **Asymmetric GPU phases**: tasks with differing research and verifier GPU counts (`1/0`, `2/1`)
  declare independent phase resources and slice `--gpu-devices` cleanly in `GeneratedTaskMixin`.
- **Frozen non-secret task-service selection**: the four external-service tasks (`improve_pdhg`,
  `kv_cache_pruning_sglang`, `legal_retrieval_augmented_reasoning`, and `llm_hpo_harness`) freeze
  non-secret URL/model variables into `<trial>/task-service-selection.json` on first preparation
  and keep API keys passthrough-only without persisting secrets.
- **Dynamic allowlist egress**: `GeneratedTaskEnvironment` implements `_requires_egress_control`
  and `validate_network_policy_support` for `NetworkMode.ALLOWLIST` while preserving strict
  `no-network` isolation on offline verifiers.

## 3. Phase Isolation and Verifier Handoff

```mermaid
flowchart LR
    T["Published Task Tree v1.4 (RO)"] --> R["assets/research + eval/research (RO)"]
    T --> X["assets/test + eval/test (RO)"]
    T --> M["assets/models[/phase] (RO)"]
    R --> E1["Research Container (allowlist/public)"]
    M --> E1
    E1 -->|"collect + Harbor sanitize"| S["/workspace/submission"]
    S --> E2["Separate Verifier Container (no-network/allowlist)"]
    X --> E2
    M --> E2
    E2 --> O["/logs/verifier/reward.json + status.json + metrics.json"]
```

- **Exact `HB_TASK_SOURCE_*` alignment**: every `provenance.json["external_sources"]` key maps
  1:1 to the `HB_TASK_SOURCE_<KEY>` variable resolved by `TaskEnvironmentMixin` and consumed by
  `environment/docker-compose.yaml` and `tests/docker-compose.yaml`.
- **Phase-aware container entrypoint**: `environment/entrypoint.sh` runs
  `bash /opt/task_bootstrap.sh --phase research` (with `TASK_BUDGET_SECS` set from
  `task.toml`) only when `TASK_TREE_PHASE=research`, leaving the verifier container clean.
- **Writable `/tests` inside verifier**: `tests/docker-compose.yaml` mounts the wrapper directory
  at `/opt/task-tests` (not `/tests`), and `tests/grade.py` executes the baked
  `/opt/task_bootstrap_runtime.py test` against `/opt/task-tree/eval/test/bootstrap_test.json`
  before delegating to `/opt/task-tree/eval/test/eval.sh`.
- **Strict numeric Harbor reward**: `tests/grade.py` verifies `reward.json` is a flat numeric
  mapping while `status.json` and `metrics.json` record four-state evaluation metadata separately.
