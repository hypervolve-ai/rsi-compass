# Shared Launch and Audit Dispatch

Research launch entry points across all six tasks share [task_launcher.py](../../infra/task_launcher.py), and post-hoc audit dispatch for both Dualbrain tasks shares [job_audit.py](../../infra/job_audit.py). This refactor consolidates host-side launch logic while leaving budgets, resources, scoring, and audit protocols defined by each task entry point and adapter.

## Interfaces and Boundaries

| Interface                          | Responsibility                                                                              | Caller Responsibility                                                                        |
| ---------------------------------- | ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `validate_output_path`             | Validates formal output directories, single-level job names, and out-of-bounds symlinks     | Supplies the task root directory and fixed output convention                                 |
| `add_environment_arguments`        | Registers `--env-import-path`, `--env-backend`, and repeatable `--env-kwarg` on CLIs        | Rejects incompatible task-local environment flags (e.g. ProteinGym `--environment`)          |
| `validate_environment_import_path` | Validates `module.path:ClassName` syntax without importing external backend modules eagerly | Surfaces CLI parse errors before config generation or Harbor launch                          |
| `apply_environment_override`       | Applies `--env-import-path`, `--env-backend` (`ComposedTaskEnvironment`), and `--env-kwarg` | Supplies the default task adapter and `*TaskMixin` import path in `build_config`             |
| `resolve_environment_class`        | Resolves concrete or composed environment classes for direct Python runners (regrade)       | Passes default class, `task_mixin`, and CLI override flags without altering recovery locks   |
| `forward_proxy_environment`        | Writes `${NAME}` references for configured proxy variables                                  | Explicitly declares extra pass-through variables; PTB also forwards `HF_ENDPOINT`            |
| `launch_environment`               | Copies host env, appends repository import paths, disables subprocess bytecode writes       | Injects dry-run auth placeholders for the selected agent into the isolated copy              |
| `run_harbor`                       | Writes temp config, launches Harbor from repo root, returns exit code, cleans up temp files | Config construction, Harbor version checks, output validation, and pre-launch task preflight |
| `audit_job`                        | Runs the task's `audit.py` sequentially, recording per-trial exit codes and dispatch status | Deciding whether to chain auditing, judge model/harness, extra CLI args, and auth preflight  |

Output directories default to `jobs/<task-dir-name>`. PTB adapters explicitly specify `jobs/gsm8k` or `jobs/math500`, and each `run.py` calls the shared directory validator; other tasks reference the shared module directly as well. Shared code never infers budgets, GPUs, scoring denominators, or audit policies from benchmark names.

Proxy values exist only in the subprocess environment; the shared forwarding helper stores variable references and never resolves or writes host proxy credentials. `launch_environment` does not mutate the caller's dictionary or `os.environ`. Research mounts and task-fixed services remain managed by each task's configuration.

## PTB Implementation Ownership

GSM8K and MATH-500 each maintain their own `environment.py`, `regrade.py`, `run.py`, and `audit.py` (with shared host helpers under `tasks/post_training_common/`), declaring budgets and environments directly in `task.toml` and their own modules just like other tasks. `infra/ptb/` has been removed, and configs and presets reference class paths inside each task directly. The two tasks do not import each other. Historical job configs and provenance snapshots remain untouched in place, with no forwarding or automatic translation for old class paths. Output locations, locked task definitions, scoring, and audit protocols remain unchanged.

## Shared Audit and Recovery Boundaries

`infra/audit.py` retains trajectory rendering, parameterized evidence snapshots, hashing, verdict schema/validation, and `run_codex_judge`. PTB's four judge categories, prompts, material locations, evidence exclusion rules, accuracy aggregation, and audit reuse live in each task's `audit.py`. JEV and Dualbrain also consume the shared primitives directly. The legacy shared audit entry point has been removed; PTB uses `audit.py` and `audit.py reuse` and no longer accepts `--task`. Reuse requires matching task identity and matching hashes across all checkpoint files.

The shared environment module splits Docker-agnostic lifecycle and declarative runtime specification (`TaskEnvironmentMixin`, `PhaseRuntimeSpec`, `RuntimeMount`, `GpuSpec`) from Docker Compose translation (`TaskDockerEnvironment` and `render_compose_overlay`, using Harbor's `DockerOptions` directly). Each task family factors its phase source preparation, environment variables, GPU/build specs, and runtime checks into a Docker-free `*TaskMixin` and `*TaskOptions(EnvironmentOptions)` pair, leaving each task's Docker class as a thin combination with `TaskDockerEnvironment` that produces identical Compose inputs and overlays. Each phase emits a normalized `environment/<phase>/runtime-environment.json` receipt (with `TaskDockerEnvironment` also keeping `container.json` for historical compatibility), and recovery/audit readers support both formats. All ten task launchers, standalone regrade/recovery CLIs, and outer evolution runners (`skills_evolve` and `search`) accept `--env-import-path module.path:ClassName` (full adapter replacement), `--env-backend module.path:ClassName` (composing the backend base with the task's `*TaskMixin` via `ComposedTaskEnvironment` / `compose_task_environment`), and repeatable `--env-kwarg NAME=VALUE` (JSON or string coercion, rejecting locked recovery field overrides) while keeping each task's default Docker adapter unchanged when omitted. `TaskEnvironmentMixin` provides opt-in post-phase duplicate storage cleanup (`PRUNE_COLLECTED_STORAGE = False` by default). `PTBEnvironment` opts in (`PRUNE_COLLECTED_STORAGE = True`), clearing collected `live-storage/` inside the research container before shutdown (once `collection.json` and `artifacts/manifest.json` confirm collection) and removing host `verifier-inputs/` after terminal scoring (`completed` / `invalid_submission` with reward), recording receipts in `environment/<phase>/storage-cleanup.json` while preserving storage on failure for `regrade --mode recover`. PTB's `finish_research.py` also strips intermediate workspace weights/optimizers (`.safetensors`, `.bin`, `.pt`, `.pth`) and `.cache/` under `/app/work` after hashing `/app/output/final_model`, leaving `/app/output` and audit-visible workspace evidence intact. Existing research instructions, scoring protocols, and audit policies are unchanged; standalone post-hoc slimming for historical jobs is available via `scripts/slim_jobs.py`. PTB's `PTBOptions` defines single-GPU `gpu_device`, while JEV and CUA declare their own multi-GPU or website options. Shared recovery reads original device records, while tasks supply device counts, research-to-scoring subset selection, budget defaults, and GPU flag descriptions. JEV continues selecting the scoring subset according to the original Compose order rather than guessing from `nvidia-smi` order.

Verification covers both PTB audit CLIs, judge results, checkpoint/task identity binding, per-task options, original GPU selection, original deadlines, and provenance restoration; generated materials and scoring protocols remain unchanged. CPU tests use judge test doubles and do not represent real model audits or GPU scores.

## Agent Configuration and Preparation

All task launchers parse the same set of agent flags via `infra/agent_config.py`, while tasks continue constructing budgets, resources, and fixed services. Shared presets live in `configs/agents/`—including `claude-code-glm-5.3-flash-max.json`, `claude-code-opus-5-max.json`, and `codex-gpt-6.1-sol-max.json`, all with `effort=max`—with no duplicate copies inside tasks. Claude Code uses `infra.claude_agent:PreparedClaude`, while Codex presets and `--agent codex` use `infra.codex_agent:PreparedCodex` (pinning CLI 0.166.0 and the Responses API). The Codex adapter subclasses the native runner and supports optional `kwargs.experience` through the shared `ExperienceSpec`, using the same experience path resolution rules across both harnesses. Preset entry-point tests cover budgets, output directories, and harness selection across all tasks, and Codex instance tests check `max` parameters and credential references. PTB does not load extra researcher instructions or plugins. The configuration provenance record is written to `agent-config.json` at the actual Harbor job root after the subprocess exits; differing new records are saved under distinct filenames without overwriting older ones. PreparedClaude stores its CLI container identity receipt in `<trial>/agent/setup/runtime-identity.json`; Codex uses Harbor's native installation and trajectory version records, writing experience package install/cleanup receipts to that path only when an experience package is enabled. See the [Agent Preparation Guide](agent-preparation.md) for the full provenance contract, cache scope, and acceptance details.

## Current Interfaces

Both PTB research and new regrading select GPUs uniformly via `--gpu-devices` and do not read `PTB_GPU_DEVICE`. Regrade reports store scoring status solely under `evaluation` without emitting a duplicate `result` field. GSM8K preparation always verifies offline loading, removing the no-op `--check-offline` flag. Budget rules and `regrade` dispatch remain unchanged. `--dry-run` continues invoking Harbor for PTB/JEV, while Dualbrain `--dry-run` continues validating and printing `JobConfig` without spawning processes or contacting services.

Audit dispatch accepts only trials that have both `config.json` and `result.json`; unfinished trials or empty jobs return non-zero. Judge failures continue to be recorded in `diagnostics/audit-launch.json` without modifying original rewards. `completed` in that report indicates only that audit dispatch succeeded; experiment completion and aggregation eligibility must still be read from task audit reports. Launchers preserve the Harbor-failure-first exit code rule: `harbor_status or audit_status`.

## Verification

[Launcher regression tests](../../tests/test_task_launcher.py) cover six-task configuration and dry-run behavior, host environment immutability, proxy variable references, directory boundary checks, temp-config cleanup, and three-task audit flags, failure propagation, and preservation of original rewards. Task validation and the full CPU test suite are executed per repository conventions. These checks do not cover real training, GPU inference, website scoring, or live judge model calls. See the [Design Document](../design/task-runtime-unification.md) for the complete runtime unification plan.

## Unified Environment Configuration

Research, audit, and regrading entry points use `infra/env_config.py` to read the root `.env` or a specified file within a per-invocation context without mutating the host environment; shell values take precedence, and explicit model/URL/key-name flags override further. Fixed services mount only task-declared fields, and recovery retains the source file record while continuing to verify service identity. See [Environment Configuration](env-configuration.md) for the variable list, role mapping, and verification details.

## Dualbrain Task Name Migration

The current entry points are `tasks/dualbrain_harness_task_b/` (B Research) and `tasks/dualbrain_harness_task_n/` (N Web), with task IDs `hypervolve/dualbrain-harness-task-b` and `hypervolve/dualbrain-harness-task-n`. Launch configs, Python imports, generation templates, regrading code snapshots, tests, and documentation references all use the new directories. New experiments continue to write under `jobs/dualbrain_research/` and `jobs/dualbrain_web/`, with output validation explicitly targeting each directory.

Historical directories are not moved; invoke the new commands and pass the original trial path verbatim to `--trial`:

```bash
uv run python tasks/dualbrain_harness_task_n/run.py regrade --mode recover \
  --trial jobs/dualbrain_web_glm/<old_job>/<old_trial> --name <recovery_name>
uv run python tasks/dualbrain_harness_task_b/audit.py \
  --trial jobs/dualbrain_research/<old_job>/<old_trial> \
  --judge-model "$AUDIT_MODEL" --agent-identity "$AGENT_IDENTITY"
```

Each task's `LEGACY_TASK_NAMES` lists both historical directory names (with and without `_glm`), and `recovery_context(..., aliases=...)` expands only name matching without rewriting original configs or altering deadlines, frozen provenance, submission hashes, model identities, or eligibility checks. Research's `new` regrading also recognizes legacy names, and both audits accept original trial paths. Locked task configurations, published assets, and research instructions are unchanged.

Service has been removed while its historical experiment directories remain in place. Regressions cover the new task IDs with preserved output directories, recovery across both generations of legacy names, cross-task rejection, and byte-level immutability of historical configs. See [Task Runtime Infrastructure](../design/task-runtime-unification.md#dualbrain-task-name-migration-2026-11-30-implemented) for design details.

## Cluster Sandbox Backend Usage

Any task launcher, standalone `regrade` entry point, or outer evolution runner can run without a local Docker daemon or local GPU by composing its `*TaskMixin` with `infra.cluster_environment:ClusterSandboxEnvironment` and supplying an operator-local YAML profile via `RSI_CLUSTER_CONFIG` or `--env-kwarg cluster_config=/path/to/cluster.yaml`:

```bash
RSI_CLUSTER_CONFIG="$HOME/.config/rsi-cluster.yaml" \
uv run python tasks/post_training_task_b/run.py \
  --agent-config configs/agents/claude-code-glm-5.3-flash-max.json \
  --env-backend infra.cluster_environment:ClusterSandboxEnvironment \
  --job-name ptb_cluster_baseline
```

- **Driver routing**: `ClusterSandboxEnvironment` routes `gpus == 0` phases to the configured CPU sandbox gateway and `gpus >= 1` phases to the GPU job proxy (`--env-kwarg driver=gateway|gpu-proxy` overrides routing).
- **Egress relay**: `egress_proxy_mode` defaults to `auto` (`host` for GPU proxy phases so air-gapped GPU compute nodes reach allowed endpoints through the host's `HostEgressRelay` under live `NetworkPolicy` enforcement; `pod` for gateway phases; disabled for `no-network` phases).
- **Terminus2OPT worker venv**: When prebuilt remote target images omit `/opt/t2opt-worker-venv`, pass `--env-kwarg target_worker_venv=/path/to/t2opt-worker-venv` on shared storage so inner target containers mount the read-only `harbor==0.26.0` worker runtime cleanly.
- **Asset permissions**: `scripts/fetch_assets.py` marks extracted asset roots `0755` so isolated `unshare -rn` user-namespace verifiers on shared storage can traverse them cleanly. Never commit personal cluster config files, internal URLs, or API key files into the repository.
