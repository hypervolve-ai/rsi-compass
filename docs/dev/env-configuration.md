# Unified Environment Configuration

All tasks read the repository root `.env` by default; copy [.env.example](../../.env.example) and fill in only the roles needed for the current run. Never commit real secrets to Git. Existing AgentConfigs continue to hold harness, CLI installation, effort, and related settings. See [Task Runtime Unification](../design/task-runtime-unification.md) for the design boundaries.

```bash
cp .env.example .env
uv run python tasks/post_training_task_b/run.py --agent-config configs/agents/claude-code-glm-5.3-flash-max.json --dry-run
uv run python tasks/post_training_task_n/audit.py --trial "$TRIAL" --output "$TRIAL/audits" --env-file /path/to/run.env
```

## Sources and Precedence

Explicit CLI flags > shell environment variables > selected `.env` > AgentConfig defaults. The default file is always located relative to the repository root regardless of the invoking working directory; `--env-file` replaces the default file rather than layering on top of it. Specifying a nonexistent `--env-file` fails with an error; when the default `.env` does not exist, shell environment variables or native client configuration can still be used. Empty values do not supply models or keys. Files are parsed using dotenv syntax without executing shell commands or expanding `${...}`. The selected file path is passed to Harbor and audit subprocesses via the internal `HVB_ENV_FILE` variable so secret values are never written into config files.

`infra/env_config.py` stores configuration in an invocation context without mutating `os.environ`; thread-pool judges propagate the context explicitly. `--help` does not require an env file to exist. Dry-run reads configuration to display the resolved model, URL, and credential variable name without validating remote endpoints, launching judges, or creating fixed-service credential files.

## Three Roles

| Role           | Fields                                                                                                                | Consumed By                                      |
| -------------- | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| Research Agent | `AGENT_MODEL`, `AGENT_BASE_URL`, `AGENT_API_KEY`                                                                      | Unified AgentConfig resolution & Harbor research |
| Policy Audit   | `AUDIT_MODEL`, `AUDIT_BASE_URL`, `AUDIT_API_KEY`                                                                      | Per-task standalone judge processes              |
| Task Services  | `SLOW_BRAIN_MODEL`, `GATEWAY_URL`, `GATEWAY_AUTH_TOKEN`, `JEV_API_URL`, `JEV_API_KEY`, `JEV_MODEL`, `JEV_HTTPS_PROXY` | Both Dualbrain research and scoring environments |

Research CLI flags `--model`, `--base-url`, and `--api-key-name` take highest precedence. `AGENT_API_KEY` is passed to Harbor as a variable reference rather than embedded in config JSON; when a preset already declares an auth variable name, that name is preserved and its value is mapped to `${AGENT_API_KEY}`. For example, Claude presets keep `ANTHROPIC_AUTH_TOKEN` so authentication continues to use Bearer auth instead of switching to `x-api-key`; `AGENT_API_KEY` is used directly as the credential variable name only when no auth variable name is declared. When unified fields are omitted, AgentConfig and native client connections remain usable; audit or fixed-service keys are never automatically reused as research keys. Shared Claude presets update their model mappings automatically when the research model is explicitly overridden. Task budgets, resources, and grading/user-simulator models are defined by the task and are unaffected by `AGENT_MODEL`. In Dualbrain tasks, the slow brain is selected by `SLOW_BRAIN_MODEL` and the fast brain by `JEV_MODEL`.

For auditing, `--judge-model` overrides `AUDIT_MODEL`; if neither is set, the user is prompted to provide one. Setting `AUDIT_MODEL` does not automatically enable auditing; launchers and regrading entry points that support automatic audit handoff still require passing `--audit-model` (its value may be omitted to fall back to `AUDIT_MODEL`). PTB and JEV audits continue to be invoked separately according to their task instructions.

Unified audit URL and key must be provided together. Claude judges map them to Anthropic environment fields; Codex judges pass `-c model_providers` for the current invocation using the Responses API and `AUDIT_API_KEY` without modifying host Codex config. See the [official Codex app-server configuration example](https://developers.openai.com/siwc/token-sharing-open-source/codex-app-server) for the parameter format. When both are omitted, the chosen client's native authentication is preserved: Claude may use `ANTHROPIC_BASE_URL`/`ANTHROPIC_API_KEY`, and Codex may use an existing login. Once unified audit fields are set, they are never mixed with other roles or native auth variables. The configured URL must support the selected judge's protocol; there is no automatic protocol translation or network service discovery.

## Automatic URL Normalization

`AGENT_BASE_URL` and `AUDIT_BASE_URL` can be set uniformly to the service root URL with or without a trailing `/v1`:

```dotenv
AGENT_BASE_URL=https://models.example.com
AUDIT_BASE_URL=https://models.example.com
```

The shared `normalize_base_url()` adjusts the path according to the selected harness rather than guessing the protocol from the model name:

| Harness     | URL Passed to Client            | Client Request Path |
| ----------- | ------------------------------- | ------------------- |
| Claude Code | `https://models.example.com`    | `/v1/messages`      |
| Codex       | `https://models.example.com/v1` | `/v1/responses`     |

Research entry points normalize `base_url` after resolving CLI, shell, `.env`, and AgentConfig precedence. Supported targets are `claude-code`, `codex`, the repository's `PreparedClaude`, and explicit import paths for the corresponding Harbor classes; URLs for other custom agents and ACP are left untouched. Audit entry points normalize the unified URL according to the selected judge; Claude's native `ANTHROPIC_BASE_URL` uses the same rule, while Codex continues using its native configuration when unified URL/key are unset.

Normalization adjusts only trailing `/v1` segments and slashes while preserving reverse-proxy path prefixes, query parameters, and fragments. For example, `https://models.example.com/team/v1/` becomes `/team` for Claude and `/team/v1` for Codex. Configure the service base URL rather than endpoint-specific paths such as `/messages` or `/responses`. The behavioral change here is that research URLs and Codex audit URLs are no longer passed verbatim; other field precedence rules, secret isolation, and fixed-service URLs (`GATEWAY_URL`, `JEV_API_URL`) remain unchanged. Normalization does not perform protocol conversion or automatic audit model selection.

## Model Selection for Dualbrain Tasks

```dotenv
AGENT_MODEL=glm-5.3-flash
SLOW_BRAIN_MODEL=glm-5.3-flash
JEV_MODEL=jev-latest
```

`AGENT_MODEL` selects the research agent, while the latter two select services called by the submitted harness; they never override one another. When `SLOW_BRAIN_MODEL` is omitted, the task falls back to `metadata.slow_brain_model`, currently defaulting to `glm-5.3-flash`. The fast brain still requires the Jev typed Q&A API and `JEV_MODEL` is mandatory; the slow brain must support the task's Anthropic Messages / metering proxy protocol.

During initial environment preparation for a run, the chosen models are written to `runtime-inputs.json.service_models`, recording only model names and never secrets. Research, scoring, and recovery reuse this frozen selection; subsequent edits to `.env` affect only new experiments. For historical runs lacking that field, the service identity is recovered from the original `environment/test/runtime.json` or `environment/research/runtime.json`. New regrading runs for Web also carry forward the original model selection while preserving that entry point's website and resource options. Credentials may be rotated, while endpoint hashes continue to be verified under the existing rules; changing service endpoints does not bypass original run identity checks.

Default GLM scoring formulas, token-to-cost conversion rates, denominators, and gates remain unchanged; other slow-brain models use the same fixed cost conversion, which does not represent actual service billing. Cross-model comparisons must state both fast-brain and slow-brain names along with the task version. Currently retained tasks are N Web 0.4.0 and B Research 0.2.0 in `dualbrain_harness_task_n` and `dualbrain_harness_task_b`, respectively, with GLM remaining the default. Legacy B/N runs can be recovered or audited through the new entry points using their original paths. Auditing interprets allowed models from the original run's selection and never reads the current `.env` to redefine rules for historical experiments.

## Fixed Services, Recovery, and Cleanup

Both Dualbrain tasks validate required fixed-service fields before launching real research; other tasks do not require these fields. The environment adapter extracts only the task-declared fixed-service fields from the unified configuration and writes them into a dedicated temporary directory under `.runs/credentials/`. The directory uses mode `0700`, the file uses mode `0600`, and the directory is mounted read-only at `/run/hb-credentials` (with `entrypoint.sh` symlinking `/opt/task-tree/assets/infer/.env` to `/run/hb-credentials/services.env` so Compose avoids single-file bind mounts). Values are restricted to single lines without newlines or quotes and are shell-quoted to match upstream parsing. The full root `.env` is never mounted, and agent or audit secrets never enter this file.

Temporary credentials owned by an environment are removed when the environment stops; provenance snapshots and reports keep only paths and never copy secrets or secret hashes. If a process is forcibly killed, a temporary directory may remain behind; manual cleanup must verify that no live container still references it and must never delete other runs by broad prefix match. `runtime-inputs.json` records `connection_env_file`, which recovery reuses by default; an explicit `--env-file` can select another file, and matching shell variables still take precedence. Temporary credentials are regenerated on each run, allowing key rotation. Research, scoring, and regrading still verify frozen model aliases and endpoint hashes so switching services cannot bypass identity constraints, and new configurations never modify prior evidence.

Published task-tree `.env` files, `CUA_CREDENTIALS_FILE`, `RESEARCH_CREDENTIALS_FILE`, and `SERVICE_CREDENTIALS_FILE` are no longer connection entry points and are neither automatically read nor modified. The former `--audit-env-file` and `--auth-env-file` flags have been unified into `--env-file`.

## External Asset Discovery

All ten Harbor tasks (`post_training_task_{b,n}`, `jev_rsi_task_{b,n}`, `dualbrain_harness_task_{b,n}`, `proteingym_task_{b,n}`, and `terminus2opt_task_{b,n}`) share one host path convention ([`infra/asset_paths.py`](../../infra/asset_paths.py)) that mirrors `/hypervolve/share/` 1:1 and reads both shell variables and repository `.env` / `--env-file` (with shell variables taking precedence):

- **Default (zero configuration)**: assets fetched via `scripts/fetch_assets.py` or prepared via `prepare_assets.py` under `~/.cache/rsi-compass/assets` are discovered automatically without sourcing per-task shell scripts; on shared clusters without a populated user cache, read paths automatically fall back to `/hypervolve/share/`.
- **Custom disk (single variable)**: set `HYPERVOLVE_ASSETS=/path/to/assets` (in the shell or `.env`) to redirect all ten tasks together.
- **Advanced per-path overrides**: individual variables (`PTB_*`, `JEV_*`, `RESEARCH_*`, `CUA_*`, `PROTEINGYM_*`, `TERMINUS2OPT_TASK_{B,N}_ASSETS`) remain highest-precedence optional overrides for split-disk placement, private scorer copies, isolated testing, and internal `regrade --mode recover` mount restoration.
- **External verification**: `uv run python infra/validate_tasks.py --external` verifies external task trees (`external_sources` in `provenance.json`) as well as prepared/shared assets for ProteinGym and Terminus2OPT (`prepare_assets.py --verify-only`), and accepts `--env-file`.
- **Container mount convention**: regardless of host asset placement, all ten tasks mount read-only task trees, datasets, models, and shared runtimes as non-nested directory mounts under container-neutral `/opt/...` and `/run/...` targets (such as `/opt/models`, `/opt/datasets`, `/opt/env/valen-train-torch210`, `/opt/task-tree/...`, `/opt/esm`, `/opt/proteingym/...`, `/run/hb-credentials`, `/opt/cua-sites`, and `/opt/cua-scoring-adapter`) rather than host cluster paths or single-file overlays. `regrade --mode recover` reads normalized `runtime-environment.json` receipts (falling back to historical `container.json`) and optional `legacy_targets` in `task.toml` so historical trials whose recorded `container.json` used `/hypervolve/share/...` destinations remain recoverable.

## Verification

CPU tests cover configuration overrides across all six tasks, explicit audit defaults, Codex arguments and key isolation, multi-threaded context propagation, temporary file field scoping and permissions, key rotation, model/endpoint drift detection, and preservation of the host environment. URL tests cover research entry points across all six tasks, config precedence, known harness import paths, both audit types, presence/absence of `/v1`, trailing slashes, reverse-proxy prefixes, and URL parameters; tests use synthetic URLs and make no real model calls. `tests/conftest.py` supplies an isolated empty env file and clears connection variables for every CPU test, and disables dependency `load_dotenv()` calls before test collection so importing the Harbor registry or LiteLLM cannot leak local secrets into the test process. Explicit `dotenv_values()` calls and test-constructed `.env` files continue to be exercised with real parsing logic. Task generation and provenance checks must still pass. Container probes use synthetic keys and network-isolated containers only, without requesting real models or starting training.
