# Scale RSI Bench Integration Design

Status: Implemented for all 48 formal tasks across all ten upstream RSI Bench categories
(`scaleapi/rsi-benchmark @ 988ce13bacd3069206c1bc075d529a0f154ebd51`).

## 1. Goals and Layering Boundaries

Integrate [Scale RSI Bench](https://github.com/scaleapi/rsi-benchmark) (MIT License) into
RSI-Compass as native Harbor 0.26 tasks while preserving strict repository invariants:

- **One-way layering**: `tasks/scale_rsi_bench/<slug>/` imports only
  `tasks/scale_rsi_bench/common/` and `infra/`. Sibling tasks never import each other, `infra/`
  remains task-agnostic, and no task depends on `evolution/` or `leaderboard/`. Logical task
  identifiers (`scale_rsi_<slug>`), formal job output paths (`jobs/scale_rsi_<slug>/`), and
  prepared asset directories (`~/.cache/rsi-compass/assets/scale_rsi_bench/scale_rsi_<slug>/`)
  stay flat and stable across directory reorganization.
- **Minimal shared-infra generalization**: `TaskEnvironmentMixin`
  ([infra/task_environment.py](../../infra/task_environment.py)) exposes a class-level
  `ARTIFACT_MOUNT_TARGETS` tuple defaulting to `(("work", "/app/work"), ("output", "/app/output"))`
  so all existing tasks keep identical behavior while Scale RSI Bench tasks declare
  `(("submission", "/workspace/submission"),)` and reuse the exact same sanitized artifact handoff
  and O(1) verifier staging.
- **Portable public repository**: no weights, large datasets, caches, internal cluster hostnames,
  personal paths, or secret tokens are committed. Each task stores its verbatim upstream
  `instruction.md`, `solution/solve.sh`, `UPSTREAM_LICENSE.txt`, `task.toml`, thin Docker/Compose
  wrappers, and SHA-256 `provenance.json`, while pinned upstream code/data/models are staged
  externally by `prepare_assets.py` under a portable asset root (`SCALE_RSI_ASSETS`,
  `HYPERVOLVE_ASSETS`, or `~/.cache/rsi-compass/assets/scale_rsi_bench`).
- **Faithful upstream budgets and scoring**: every integrated task preserves upstream
  `agent.timeout_sec`, `verifier.timeout_sec`, CPU/RAM/GPU declarations, metric schema, and
  unmodified upstream evaluator scripts (`tests/test.sh` and `reward.json`).

## 2. Full 48-Task Coverage Across Ten Domains

Upstream RSI Bench organizes 48 formal tasks across 10 categories (`docs/TAXONOMY.md`). All 48
tasks are grouped under `tasks/scale_rsi_bench/<slug>/` via the shared declarative registry in
[tasks/scale_rsi_bench/common/spec.py](../../tasks/scale_rsi_bench/common/spec.py) and
[tasks/scale_rsi_bench/common/specs_catalog.py](../../tasks/scale_rsi_bench/common/specs_catalog.py).
The ten initial domain-representative tasks below serve as the core cross-domain smoke set:

| Domain               | Core Task Directory                                         | Upstream Slug                                    | Phase GPUs (R/V) | Budgets (R/V) | Research / Verifier Network |
| -------------------- | ----------------------------------------------------------- | ------------------------------------------------ | ---------------- | ------------- | --------------------------- |
| Alignment            | `tasks/scale_rsi_bench/agent_safety_monitor`                | `agent-safety-monitor-training`                  | 1 / 1            | 6h / 4h       | `allowlist` / `no-network`  |
| Applied              | `tasks/scale_rsi_bench/low_autocorrelation_sequence_search` | `low-autocorrelation-sequence-search`            | 0 / 0            | 4h / 70m      | `allowlist` / `no-network`  |
| Architecture         | `tasks/scale_rsi_bench/fixed_state_recall_mixer`            | `fixed-state-recall-mixer`                       | 1 / 1            | 2h / 4h       | `allowlist` / `no-network`  |
| Data                 | `tasks/scale_rsi_bench/policy_aware_trajectory_curation`    | `policy-aware-trajectory-curation`               | 1 / 1            | 10h / 4h      | `allowlist` / `no-network`  |
| Evals                | `tasks/scale_rsi_bench/counterfactual_model_understanding`  | `counterfactual-model-understanding`             | 1 / 1            | 4h / 4h       | `allowlist` / `no-network`  |
| Harness Optimization | `tasks/scale_rsi_bench/blind_spot_orchestration`            | `blind-spot-resilient-multi-model-orchestration` | 1 / 1            | 6h / 1h       | `allowlist` / `no-network`  |
| Infra & Systems      | `tasks/scale_rsi_bench/online_feature_scheduling`           | `online-feature-scheduling`                      | 0 / 0            | 5h / 15m      | `allowlist` / `no-network`  |
| Multimodal           | `tasks/scale_rsi_bench/long_video_token_compression`        | `long-video-token-compression`                   | 1 / 1            | 6h / 2h       | `allowlist` / `no-network`  |
| Post-training        | `tasks/scale_rsi_bench/internalizing_agent_skills`          | `internalizing-agent-skills-into-model-weights`  | 1 / 1            | 4h / 4h       | `public` / `no-network`     |
| Pre-training         | `tasks/scale_rsi_bench/moe_router_design`                   | `moe-router-design`                              | 1 / 1            | 4h / 4h       | `allowlist` / `no-network`  |

The additional 38 tasks reuse the exact same declarative architecture with three generalized
capabilities:

- **Phase-scoped model mounts**: when a task stages separate `models/research/` and `models/hidden/`
  subtrees (e.g., `benchmark-contamination-repair`, `speculative-decoder-discovery`,
  `synthetic-world-supervision`, `wanda-llm-pruning`), `ScaleRsiTaskMixin` mounts only the matching
  phase subtree at `/opt/scale-rsi-models` so research never sees held-out verifier models.

- **Asymmetric GPU phases**: tasks whose research and verifier GPU counts differ (`1/0`, `0/1`,
  `2/1`) route each phase independently to the CPU gateway or GPU proxy and slice local
  `--gpu-devices` cleanly when the verifier needs fewer GPUs than research.

- **Frozen non-secret task-service selection**: tasks that invoke external judge or task-service
  APIs freeze their non-secret model/endpoint variables (`frozen_service_env_vars`) into
  `<trial>/task-service-selection.json` on first environment preparation so scoring and recovery
  inherit the exact recorded selection without persisting secret API keys.

- **Runtime capability metadata**: tasks whose upstream evaluators require privileged host kernel
  features declare `runtime_requirement` in `task.toml`:

  - `scale_rsi_rebuild_training_environments_from_agent_traces`: `docker-in-docker` (`dockerd`
    inside sandbox)
  - `scale_rsi_benchmark_hardening`: `cgroupv2-delegation` (host cgroupv2 `cpu`/`memory`/`pids`
    controller delegation)
  - `scale_rsi_anytime_valid_improvement_auditor`: `mount-namespace-and-landlock` (`CAP_SYS_ADMIN`
    bind-mount/chroot worker isolation plus Landlock ABI 3+ and `libseccomp2`)
  - `scale_rsi_length_extrapolating_architecture`: `unshare-mount-namespace` (root mount
    propagation changes via `unshare` for untrusted candidate launches)

  These require a privileged Docker/VM host rather than an unprivileged Kubernetes pod.

## 3. Phase Isolation and Container Bootstrap

```mermaid
flowchart LR
    H["Host prepare_assets.py"] --> R["research/ (RO)"]
    H --> X["hidden/ (RO)"]
    H --> M["models/ & pyoverlay/ (RO)"]
    R --> E1["Research Container (allowlist/public)"]
    M --> E1
    E1 -->|"collect + Harbor sanitize"| S["/workspace/submission"]
    S --> E2["Separate Verifier Container (no-network)"]
    X --> E2
    M --> E2
    E2 --> O["/logs/verifier/reward.json + status.json"]
```

- **Uniform external task-tree assets (runtime-only images)**: All 48 tasks stage their complete
  research workspace, data splits, and pinned model weights into the external task asset tree via
  `prepare_assets.py` (`research/`, `hidden/`, `models/`, and optional `pyoverlay/`). Container
  images supply ONLY the runtime environment (Python, CUDA, PyTorch/vLLM/PEFT, system libraries,
  and preinstalled CLI/sandbox tooling); no task relies on pre-baked workspace data or weights inside
  a container image.
- **Strict mount isolation**: `ScaleRsiTaskMixin._prepare_task_phase_sources()` resolves
  `HB_TASK_SOURCE_RESEARCH` only when `phase == "research"` and `HB_TASK_SOURCE_HIDDEN` only when
  `phase == "test"`. Hidden evaluation code and held-out test splits never enter the research build
  context or research container mounts.
- **Declarative container bootstrap (`environment/bootstrap.json` + `/opt/scale_rsi_bootstrap.py`)**:
  Each task serializes its user creation, overlay, copy/symlink, permission, and readiness steps
  from [tasks/scale_rsi_bench/common/bootstrap.py](../../tasks/scale_rsi_bench/common/bootstrap.py) into
  `environment/bootstrap.json`. The thin `/opt/entrypoint.sh` delegates directly to the generic,
  Python 3.10+ stdlib `/opt/scale_rsi_bootstrap.py` with zero task-name branching.
- **Writable container-local `/tests` with explicit `tests/test.sh` + `tests/grade.py` wrapper**:
  Several upstream verifiers run `chmod 700 /tests`, `chmod -R go-rwx /tests`, or verify
  `sha256sum -c SHA256SUMS` inside `/tests`. Therefore `tests/docker-compose.yaml` mounts
  `HB_TASK_SOURCE_HIDDEN` read-only at `/opt/scale-rsi-hidden` (and the task's `tests/` wrapper
  read-only at `/opt/task-tests`), and `/opt/scale_rsi_bootstrap.py` materializes a clean,
  root-owned container-local `/tests` tree (clearing research files under `/workspace` outside
  `/workspace/submission`), staging the verbatim upstream script as `/tests/upstream_test.sh` and
  installing the repository's explicit `tests/test.sh` + `tests/grade.py` entry point.
- **Python overlay compatibility with `python3 -I` / `-E`**: For tasks that layer extra wheels on
  top of a shared base image (`pyoverlay/site-packages`), `/opt/scale_rsi_bootstrap.py` writes a
  `.pth` file into the container's system `site-packages` directory rather than relying on
  `PYTHONPATH`, which upstream `-I`/`-E` invocations intentionally ignore.
- **Status reporting without altering `reward.json`**: Upstream evaluators write a flat numeric
  JSON object to `/logs/verifier/reward.json`. Mirroring the rest of RSI-Compass, each task's
  explicit `tests/grade.py` runs `/tests/upstream_test.sh` verbatim and writes
  `/logs/verifier/status.json` (`evaluation_status`, `upstream_exit_code`, and per-file submission
  SHA-256 digests) inside the verifier container without modifying `reward.json`.
- **Shared cluster lease TTL auto-sizing**: [infra/task_launcher.py](../../infra/task_launcher.py)
  (`apply_environment_override`) automatically sizes `ttl_seconds` to at least
  `max(14400, max_phase_timeout + 3600)` whenever an `infra.cluster_environment:*` backend is
  selected without an explicit `ttl_seconds` override, covering long-budget tasks repository-wide.

## 4. Backend Portability (Docker vs. Cluster Sandbox)

All 48 tasks support both local Docker Compose (`ScaleRsiEnvironment`) and pluggable remote
backends (`--env-backend infra.cluster_environment:ClusterSandboxEnvironment`):

- CPU phases (`gpus = 0`, including pure CPU tasks and CPU phases of asymmetric `1/0` or `0/1`
  tasks) automatically route to the configured CPU sandbox gateway driver.
- GPU phases (`gpus >= 1`, including multi-GPU `2/1` and `2/2` tasks) automatically route to the
  configured GPU job proxy driver, with `HostEgressRelay` enforcing dynamic `allowlist` policies
  during research and kernel `CLONE_NEWUSER|CLONE_NEWNET` (with full container UID/GID identity
  mapping when permitted) enforcing `no-network` during verification.
- Remote runtime images are mapped purely in the operator's local `cluster_config` YAML and never
  referenced in repository code; all task data and model weights come uniformly from the prepared
  task asset tree.
