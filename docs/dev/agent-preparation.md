# Research Agent Configuration, Preparation, and Identity

All tasks share configuration parsing; both Claude Code and Codex are prepared through Harbor's native setup lifecycle. Budgets, scoring, fixed model services, and task instructions continue to be maintained by each task. See [Task Runtime Unification](../design/task-runtime-unification.md) for the design boundaries.

## Configuration Entry Points

All research launchers accept either `--agent` or `--agent-config` (mutually exclusive), along with `--model`, `--base-url`, `--api-key-name`, and `--agent-kwarg NAME=VALUE`. Each `kwargs` value is parsed as JSON if valid, or kept as a string otherwise. Connection fields override in order (from lowest to highest precedence): AgentConfig defaults, the unified `.env`, shell environment variables, and explicit CLI flags; the task builder then applies the task's fixed settings. `AGENT_MODEL`, `AGENT_BASE_URL`, and `AGENT_API_KEY` serve as research connection inputs, while audit and fixed-service fields are not written into AgentConfig. See [Environment Configuration](env-configuration.md) for the complete rules. Repeated assignments to the same `kwargs` key replace the prior value rather than implicitly deep-merging native settings.

`--agent claude-code` resolves to `infra.claude_agent:PreparedClaude`, and `--agent codex` resolves to `infra.codex_agent:PreparedCodex`; custom `module:Class` paths and Harbor ACP names preserve their respective selections. Claude Code presets reference `PreparedClaude` and Codex presets reference `PreparedCodex`; both share npm preparation, identity verification, and the optional experience package lifecycle while continuing to delegate execution to Harbor's native harnesses. Presets do not define separate per-task agent classes and do not inject benchmark-specific research strategies or plugins; Claude presets append general process management constraints.

## Shared Runtime Presets

Preset filenames follow `<harness>-<model>-<effort>.json` to indicate the default runtime combination, with the CLI version stored in the config. The default Claude CLI version and its three release artifact digests are pinned in `infra/agent_cli_artifacts.json`, so routine experiments do not need to specify installation parameters.

Every task can explicitly select any of the following presets:

| Preset                                                                                                              | Default Research Model | Effort |
| ------------------------------------------------------------------------------------------------------------------- | ---------------------- | ------ |
| [claude-code-glm-5.3-flash-max.json](../../configs/agents/claude-code-glm-5.3-flash-max.json)                       | `glm-5.3-flash`        | `max`  |
| [claude-code-opus-5-max.json](../../configs/agents/claude-code-opus-5-max.json)                                     | `claude-opus-5`        | `max`  |
| [codex-gpt-6.1-sol-max.json](../../configs/agents/codex-gpt-6.1-sol-max.json)                                       | `gpt-6.1-sol`          | `max`  |
| [claude-code-deepseek-v4.1-flash-1017-max.json](../../configs/agents/claude-code-deepseek-v4.1-flash-1017-max.json) | `deepseek-v4.1-flash`  | `max`  |
| [claude-code-kimi-k3.1-pro-max.json](../../configs/agents/claude-code-kimi-k3.1-pro-max.json)                       | `kimi-k3.1-pro`        | `max`  |

The DeepSeek 1017 preset uses Claude Code 2.1.292, preserves the GLM preset's background wait and process management configuration, and sets the primary model, all three model tier aliases, and the subagent model uniformly to `deepseek-v4.1-flash`. That name is a service routing alias; verify the actually deployed version before launch and do not assume the weights are 1017 based on the alias alone. Endpoint URLs and credentials continue to come from the runtime environment and are not written into the preset. The preset disables Claude's thinking display extension via `CLAUDE_CODE_THINKING_DISPLAY_UPDATES=0`: `thinking.display=updates` in Claude Code 2.1.292's default request payload was previously rejected with HTTP 400 by that model gateway. This setting only omits the display field while keeping `thinking.type=adaptive` and `output_config.effort=max`; actual Messages tool calling must still be verified before launch, and this setting does not guarantee that all gateway timeouts are resolved.

The Kimi preset sets the primary model, all three model tier aliases, and the subagent model uniformly to `kimi-k3.1-pro`, likewise disables the thinking display extension, and keeps `effort=max`. Before launch, verify Messages streaming tool calls and non-zero input token usage so that missing input token counts from the service do not prevent Claude Code from tracking its context budget. This preset uses the CLI's default context management and does not automatically load the usage adapter or 630,000-token window setting from historical ProteinGym runs.

All of the Claude Code presets above pin CLI 2.1.292 along with their tool/settings configuration and prepare the CLI from the official npm platform package. The Opus/Sonnet/Haiku aliases and subagent model mapping all point to the selected research model. Claude authentication references `ANTHROPIC_AUTH_TOKEN`, supplied by the caller; presets contain no secret values.

The Codex preset pins CLI 0.166.0 and uses the same host cache and SHA-256 verification as Claude; authentication, execution, recovery, and trajectories remain managed by Harbor. `reasoning_effort=max` is passed as `-c model_reasoning_effort=max`, and `model_api_format=openai_responses` explicitly selects the Responses API. The [official OpenAI model documentation](https://developers.openai.com/api/docs/models/gpt-6.1-sol) confirms that this model supports `max` and requires the Responses API for tool calling. Authentication references `OPENAI_API_KEY`, which the existing resolver maps from the unified `AGENT_API_KEY` variable; `AGENT_BASE_URL` is normalized with a `/v1` suffix per Codex conventions. When routing through a proxy, the corresponding model route must also support Responses tool calling; configuration checks alone do not prove remote route availability. Each task's own budgets, environment, fixed model services, and audit parameters are still determined by the task entry point.

```bash
uv run python tasks/<task>/run.py --agent-config configs/agents/claude-code-glm-5.3-flash-max.json
uv run python tasks/<task>/run.py --agent-config configs/agents/claude-code-opus-5-max.json --model claude-opus-5
uv run python tasks/<task>/run.py --agent-config configs/agents/codex-gpt-6.1-sol-max.json --model gpt-6.1-sol
```

`AGENT_MODEL` still overrides a preset's default model; the examples above explicitly pass `--model` so that a GLM setting in the shell or `.env` does not override the selected Opus 5 or GPT-6.1-Sol model. The Opus 5 and Codex presets are covered by CPU tests for configuration parsing and every task entry point; Codex tests also verify the actual adapter's `max` argument, Responses protocol, and credential reference. Local Codex 0.166.0 has been verified to parse the `max` configuration, and experience packages have the offline CPU container probe described below. Real model calls and full research experiment acceptance have not yet been run for these two new presets.

Shared presets are research runtime configurations maintained in repository Git; they are not added to task `provenance.files` and do not alter task scoring definitions. The two former PTB configs have been consolidated and deleted with no in-task copies or legacy path forwarding; pre-migration hashes and rationale are preserved in each task's provenance record. Other research configurations continue to use `--agent` or a custom `--agent-config`; these presets are never applied automatically.

Minimal Claude AgentConfig example:

```json
{
  "name": "claude-code",
  "model_name": "your-research-model",
  "model_api_key_name": "RESEARCH_API_KEY",
  "kwargs": {
    "version": "2.1.292"
  }
}
```

The default cache is `.runs/agent-cache/` in the current workspace. A shared cache can be specified via `kwargs.runtime.cache_dir`; relative paths inside a config file resolve against the config file's directory, relative paths from `--agent-kwarg` resolve against the invoking working directory, and the launcher converts them to absolute paths. Direct adapter construction requires an absolute cache path. Separate workspaces share downloads only when configured with the same cache directory. PTB has removed `material_dir` and additional directory instruction loading; task instructions and budgets continue to come from Harbor's instruction input.

## Background Tasks and Research Termination

Claude 2.1.292 fixed the issue where non-interactive runs stopped background commands roughly five seconds after a response finished; see the [upstream changelog](https://github.com/anthropics/claude-code/blob/main/CHANGELOG.md#21292). When using the shared Claude presets above, the following additional environment variables are set:

| Environment Variable                   | Value      | Purpose                                                                                                            |
| -------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------ |
| `CLAUDE_CODE_PRINT_BG_WAIT_CEILING_MS` | `0`        | Prevents the CLI's idle wait ceiling from prematurely terminating background work                                  |
| `BASH_DEFAULT_TIMEOUT_MS`              | `86400000` | Sets the default shell command wait ceiling to 24 hours so the new CLI's 10-minute default does not abort training |
| `BASH_MAX_TIMEOUT_MS`                  | `86400000` | Allows the model to request the same wait ceiling for long-running commands                                        |

The 24-hour value is a command wait ceiling, not additional research budget. Harbor still cancels research at the task's original deadline, stops background writes, and collects artifacts. When no background work is running, a normal agent return still ends research; the harness does not force exhausting the budget, restart the CLI, or resume based on whether a model directory exists. Custom AgentConfigs may set these native environment variables themselves; passing `--agent claude-code` alone does not automatically apply preset environment settings. Past runs retain their original CLI identity and failure records and cannot be turned into the same successful run by replacing versions, clearing outputs, or extending time.

`tests/integration/claude_background_tasks.py` uses a local deterministic Messages server inside a no-GPU, network-isolated container: the CLI launches a background Bash command that writes a file after a 20-second delay, immediately returns `end_turn`, and then receives the notification and collects the file. The real 2.1.277 CLI issues only two requests, produces no file, and fails the regression assertion; 2.1.292 issues four requests and completes collection. `--mode timeout` sets the Harbor research budget to 8 seconds and verifies that it still cancels the background command and finishes cleanup rather than waiting 24 hours. The probe accepts `--runtime-lock` pointing to a full release artifact record to re-verify older versions, with detailed evidence stored in the local run directory.

## Process Management Constraints for Claude Presets

Claude presets allow stopping processes launched by the agent itself rather than blanket-blocking `pkill` or `killall`. `append_system_prompt` requires verifying target ownership and protecting the invoking shell, the research agent, and their ancestor processes:

- Use the task ID and `TaskStop` for native background tasks.
- For self-launched processes, record the PID, `/proc` start time, and command identity, and stop only that PID after verification.
- When matching by name or command line, preview and verify all targets with `pgrep -A` first, then run `pkill -A` (`--ignore-ancestors`) with the exact same selection criteria; prefer adding `-x` when matching by process name. If `-A` is unsupported, fall back to verified PIDs.
- `killall` has no option to exclude ancestor processes; use it only after confirming that every process with that name belongs to the current task and will not match the shell, agent, or their ancestors. Otherwise use verified PIDs or `pkill -A -x`.
- Split stopping and restarting into two separate tool calls; after starting a process, confirm that it stays alive and advances its logs before waiting.
- When a tool exits non-zero, investigate the failure first rather than assuming subsequent steps in the same command succeeded.

Because the parent shell of a compound command also contains the script name in its command line, `pkill -f script.py; ...` can match that parent shell and prevent the subsequent restart from running. The current image ships procps-ng 4.0.4, which supports `pkill -A` to exclude ancestor processes in the call chain (see the [pgrep/pkill man page](https://man7.org/linux/man-pages/man1/pgrep.1.html)). Because `-A` still does not restrict target ownership, additional verification remains required. The current image does not have `killall` installed; the guidance above applies to environments where it is installed. Blanket command blocking was not adopted because it also blocks legitimate calls with protective flags, and the harness does not attempt to automatically parse or rewrite arbitrary shell commands. These are invocation guidelines—native ancestor protection is active only when `-A` is actually passed—not mandatory interception or OS-level security isolation. Existing cleanup of container writer processes at task end does not go through Claude's Bash permission matching, and budgets and scoring logic remain unchanged.

The verification entry point is `tests/integration/claude_background_tasks.py --mode process-control --agent-config <preset>`. With real Claude 2.1.292, a network-isolated CPU container, and a local deterministic server, the old blanket-block configuration rejected a valid `pkill -A -f`; the new configuration allows it to stop the targeted worker, subsequent shell markers and CLI calls complete normally, and the other worker remains alive. A separate tool call restarts the target, then verifies its PID and start time before stopping it, exercising the explicit PID path. This change affects only new experiments that parse the preset afterward; running campaigns use frozen configurations and do not hot-patch active sessions.

## Automatic Preparation and Reuse

The Codex preset for GPT-6.2-Sol defines a `bench_responses` provider through native `kwargs.config`, setting `wire_api=responses`, `env_key=OPENAI_API_KEY`, and `supports_websockets=false`; the base URL is still passed from Harbor's runtime configuration without hardcoding endpoints or credentials. This directs gateways without WebSocket support to use HTTP/SSE; see the [Codex configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference). Codex 0.166.0's built-in OpenAI provider may try WebSocket first, and on gateways that do not support upgrades, differing failure status codes affect whether it falls back to HTTP. A successful fallback through the local HTTP relay during evolution does not prove that direct gateway connections during research will also succeed, so verify actual tool reads and writes on both paths before launch. This configuration does not change the model name, `max` reasoning effort, task budgets, or scoring protocol.

Claude and Codex share the same preparation flow in `infra/cli_preparation.py`, with CLI release artifacts pinned in `infra/agent_cli_artifacts.json`. The currently verified target is Linux x86_64, and the Claude platform package requires glibc; unsupported platforms fail before downloading. Default CLI versions are 2.1.292 and 0.166.0, respectively.

1. Check the in-container executable on the native harness `PATH`, the full platform package digest, and the reported version; reuse only if all match.
2. Otherwise read the host cache, re-verify SHA-256 digests for the archive, primary binary, and unpacked directory tree, and upload the full platform package.
3. On a cache miss, the research container downloads the pinned platform package over HTTPS from the official npm registry, and the host verifies, safely unpacks, and atomically publishes it into the cache; subsequent containers using the same artifact need no network download.

Preparation uses the official npm CLI platform distribution packages: `@anthropic-ai/claude-code-linux-x64@2.1.292` for Claude and `@openai/codex@0.166.0-linux-x64` for Codex (which the main package's `@openai/codex-linux-x64` alias points to). The platform tarball is downloaded directly and all of its files are preserved; npm install scripts are not executed, and Node/npm is not required to prepare the CLI. Codex's code-mode host, search utilities, sandbox, and other resources must preserve their relative paths alongside the primary executable rather than copying only an npm JS wrapper or a single binary.

`kwargs.runtime` is shared by both harnesses; omitted fields are populated from the artifact lock above:

- `cache_dir`: host cache directory, defaulting to `.runs/agent-cache/`.
- `sha256`: SHA-256 digest of the primary CLI binary.
- `archive_sha256`: SHA-256 digest of the full npm tarball.
- `tree_sha256`: digest of the unpacked directory tree computed via `infra.agent_runtime.package_digest()`, binding all file contents, relative paths, and executable bits.

When updating default artifacts, fetch official npm metadata first, check `dist.integrity`, inspect the platform package layout, compute all three digests, and update the artifact lock and tests. Custom CLI versions must explicitly supply all three digests and follow the same supported platform package layout; `latest` and version-string-only checks are disallowed. Omitted fields for the default version are filled in automatically, while explicitly empty digests fail.

Compatibility changes: `runtime.sdk_version` has been removed, and `runtime.source` / `runtime.path` remain unsupported. Legacy SDK caches and historical run records are preserved in place but are not treated as full npm platform packages; switching for the first time requires populating the new npm cache. Both adapters reject `skip_install=true`; an existing complete CLI platform package is reused automatically via identity verification. Bare binaries or legacy npm wrappers still require preparing the full verified directory even if their version matches. Native Harbor classes remain explicitly selectable, though their installation and identity guarantees are outside these two preparation adapters.

CLIs are installed under the research user's `.local/share/hvb-agents/`, with `.local/bin/` symlinks pointing to the primary binary inside the package. Codex also updates the command entry point selected by Harbor's native nvm/PATH so that legacy wrappers cannot shadow the verified binary. Preparation makes no model calls and counts toward Harbor setup; model interaction continues to use the native CLI while preserving the original research budget.

## Experience Packages

`PreparedClaude` and `PreparedCodex` use the same `kwargs.experience` schema:

```json
{
  "experience": {
    "path": "/absolute/path/to/experience",
    "tree_sha256": "<64-char SHA-256 generated by tree_digest>"
  }
}
```

Add these fields to `kwargs` in the chosen AgentConfig while preserving the existing version, effort, and runtime settings. You can also pass `--agent-kwarg 'experience={"path":"/absolute/path/to/experience","tree_sha256":"..."}'`. Relative paths in config files resolve relative to the AgentConfig file directory, CLI relative paths resolve relative to the current working directory, and both are converted to absolute paths during parsing. Direct adapter construction expects an absolute path. `--dry-run` validates the configuration, whereas the directory structure and content hash are verified just before model interaction starts.

The experience package root must contain exactly one entry file: either `CLAUDE.md` or `AGENTS.md`. All other files must live under `skills/`; symlinks, unknown root files, missing or duplicate entry files, and any post-freeze content mutations cause loading to fail. The digest algorithm in `infra.agent_runtime.tree_digest(Path(...))` is unchanged, so existing `CLAUDE.md` packages can be used directly across harnesses. The entry filename is mapped at installation time without rewriting the source directory, instruction prose, or skill contents; harness-specific guidance remains the author's responsibility.

| Harness     | Global Instructions                               | Skills                                             |
| ----------- | ------------------------------------------------- | -------------------------------------------------- |
| Claude Code | `/logs/agent/sessions/CLAUDE.md`                  | `/logs/agent/sessions/skills/<package-entry-name>` |
| Codex       | `$CODEX_HOME/AGENTS.md` set by Harbor for the run | `$HOME/.agents/skills/hvb-experience-<unique-id>/` |

Both adapters share `infra/agent_experience.py` for installation and cleanup. It uploads a temporary copy of the package and maps the entry file and skills via exclusive symlinks, refusing to proceed if target paths already contain files, directories, or symlinks so existing instructions are never overwritten. Specific conflict checks cover:

- Claude: the current session's `CLAUDE.md` and colliding target names for each skill entry in the package, plus matching entry names in `~/.claude/skills/` and any explicit `skills_dir` because Harbor later copies those native sources into the session directory and could overwrite the experience package.
- Codex: `AGENTS.md` and `AGENTS.override.md` in the current Codex home; the skills symlink uses a per-run unique name. Discovery follows Codex's official [global AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md) and [user skills](https://learn.chatgpt.com/docs/build-skills) rules.

After completion, error, cancellation, or mid-install failure, both adapters attempt to remove the symlinks and uploaded directory within a 30-second cleanup window. Only symlinks still pointing to the current uploaded material are removed; replaced files, other skills, and session logs are preserved, and cleanup no longer depends on the host source directory still existing. Cleanup failures are recorded in the receipt; if a run already raised an exception, the original exception is preserved, whereas an otherwise successful run raises the cleanup exception so an uncleaned state is never reported as success. Container loss or forced termination cannot guarantee cleanup; refer to the receipt and actual on-disk files.

When no experience package is provided, each adapter delegates directly to its native `run()` without creating instruction files or experience records. Both adapters support experience packages only in native execution mode; ACP mode with an experience package fails explicitly in `acp_install()`, while ACP mode without a package continues delegating to native ACP installation. Native recovery remains handled by Harbor: each recovery re-verifies and re-installs the selected package without deleting existing session history or adjusting the original research budget. Legacy Claude experience files left behind in a session directory are treated as pre-existing material—never automatically deleted or overwritten—so a new installation reports the conflict explicitly.

Both adapters install the material just before model interaction starts; this step occurs inside `run()` and counts against the research-phase budget. The `experience` section of `agent/setup/runtime-identity.json` uniformly records the digest, file list, entry filename, `status=installed|error`, and (after installation is attempted) `cleanup_status=completed|error`, plus `cleanup_error_type` on cleanup failure. Both adapters merge the experience record into the existing CLI identity receipt rather than overwriting setup results; new Codex receipts include both CLI and platform-package identity, while historical experience-only receipts are not backfilled. Successful installation does not imply that the model followed every recommendation—inspect the trajectory to verify adoption. Generating experience packages is the responsibility of outer summarization/evolution workflows.

## Cache

The default host cache is `.runs/agent-cache/` and can be shared across workspaces via `runtime.cache_dir`; the cache is never bind-mounted into task containers. Cache keys include the harness, npm package name and version, platform, and all three digests. Each cache entry stores `package.tgz`, `payload/`, and an identity record. A per-key process file lock serializes population, and entries are published atomically only after full download, rejection of out-of-bounds/symlink/special archive members, safe extraction, and digest verification. Every cache hit re-verifies the tarball, all unpacked files, and the primary binary; corruption fails immediately without silently switching channels or versions. On cancellation, cleanup waits for any in-flight local extraction to finish before removing the private staging directory so background threads cannot write partial files afterward.

The full directory tree and CLI version are verified again inside the container. `requested.source=npm` identifies the distribution channel rather than an optional install mode. Verification characterizes identity at setup time; it does not guarantee that writable installation directories remain unchanged during research, nor does it prove remote model weight identity.

## Records and Limitations

- `jobs/<benchmark>/<job>/agent-config.json`: a redacted summary of the final agent configuration together with per-field provenance. The launcher writes it after the Harbor subprocess exits and `config.json` exists; differing new records are saved under uniquely suffixed filenames without overwriting prior records. If the launcher is forcibly killed, this supplementary record may be absent, and Harbor's `config.json` remains the authoritative run config.
- `<trial>/agent/setup/runtime-identity.json`: preparation status for both harnesses, expected vs. observed versions and hashes, actual paths, platform, UID, cache hits, in-container reuse status, and resolved effort/thinking/turns options. Installation or configuration failures record the error type, and research does not proceed.

The provenance receipt omits unknown `kwargs`, inline settings, and literal environment variable values; credential variable references may be kept, and endpoint URLs record only the origin. It is not a directly replayable full configuration. Actual connectivity and authentication remain delegated to Harbor; all three roles draw inputs from the unified env file and are mapped per selected client. CLI identity covers the `PATH` executable, full npm platform package, and reported version at setup time, not OS dependencies or subsequent file changes. The model field records the configured choice, not empirical proof of backend model weights.

## Verification

`tests/test_agent_experience.py` runs a shared lifecycle contract test suite against both adapters covering both entry filenames, cleanup on success/failure/cancellation, conflicts with existing instructions and native Claude skills sources, rollback on mid-install failure, preserving the original exception over cleanup errors, recovery, and ACP rejection. Real shell file operations verify preservation of existing skills, replaced files, and session logs, as well as zero residue on subsequent no-package runs in the same environment. `tests/test_cli_preparation.py` verifies shared installation and receipts for both harnesses; `tests/test_agent_runtime.py` covers auxiliary-file and executable-bit corruption, malicious archives, concurrent locks, and cancellation. Experience tests continue to cover both native invocations.

The real Codex CLI probe uses a caller-supplied pinned npm platform package and an existing CPU image with container networking set to `none`, talking only to a deterministic in-container mock Responses server:

```bash
uv run python tests/integration/codex_experience.py \
  --image "$LOCAL_IMAGE" --package /absolute/path/to/codex-0.166.0-linux-x64.tgz \
  --output .runs/codex-experience-probe
```

The probe verifies that the first request includes the experience instructions and skills directory, then runs a no-package configuration in the same container to confirm nothing remains behind. The report records the CLI version and request inspection results; this does not validate model reasoning quality or GPU evaluation.

2026-11-30: Harbor 0.26.0 and Codex CLI 0.166.0 passed the probe above in a network-isolated CPU container built on an existing PTB base image. Instructions and skills directories for both `CLAUDE.md` and `AGENTS.md` entries appeared in real CLI requests; subsequent no-package requests in the same container omitted them, and all symlinks and temporary files were cleaned up. Raw evidence is saved under `.runs/codex-experience-development/native-probe-03/`; requests were handled by a local fixed-response server with no external model calls.

Claude uses a comparable network-isolated CPU probe with a pinned npm platform package and a deterministic in-container mock Messages server:

```bash
uv run python tests/integration/claude_experience.py \
  --image "$LOCAL_IMAGE" --package /absolute/path/to/claude-code-linux-x64-2.1.277.tgz \
  --output .runs/claude-experience-probe
```

The probe sequentially executes both entry formats and a no-package run in the same session directory, checking that instructions and skill descriptions appear in real CLI requests and are cleaned up afterward. It makes no external model calls and does not validate research scores; CLI installation, caching, and identity verification follow each harness's existing implementation.

2026-11-30 (post-lifecycle alignment): Both network-isolated CPU probes passed with Harbor 0.26.0, Claude CLI 2.1.277, and Codex CLI 0.166.0. Instructions and skill descriptions for both entry types entered real CLI requests for each harness, and subsequent no-package runs in the same containers no longer included them. Evidence is stored under `.runs/experience-alignment/claude-probe-02/` and `.runs/experience-alignment/codex-probe-01/`.

Unit tests cover cross-task parameter consistency, field provenance, credential omission, task budgets, cache corruption, concurrent process locks and cancellation cleanup, default pinned versions, initial downloads and subsequent cache hits, full npm platform package reuse, reuse on matching preinstalled CLIs vs. replacement on mismatch, and failure receipts.

The CPU container probe uses an existing local Linux/Python image and a fresh empty cache: the first container downloads over the network, the second container runs offline and hits the cache, and each container also verifies in-container reuse of the installed CLI. It inspects only the CLI and neither starts training nor calls any model:

```bash
uv run python tests/integration/agent_preparation.py \
  --image "$LOCAL_IMAGE" --output .runs/agent-preparation-check
```

The probe removes only the containers it creates. Initial preparation inherits download proxies from the invoking environment and requires working package download connectivity; subsequent runs sharing the same cache need no downloads. By default it verifies both Claude and Codex; pass `--agents claude-code` or `--agents codex` to narrow scope. CPU checks do not represent real research scores, scoring correctness, or equivalence across harnesses.

2026-11-30 npm unified preparation acceptance: With Harbor 0.26.0 on existing PTB image `c20e281810aa` in Linux x86_64/glibc non-root CPU containers, both Claude 2.1.277 and Codex 0.166.0 passed empty-cache initial download, host-cache hit in a second `network=none` container, and full platform-package reuse on repeated setup in both containers. Both verified digests of the primary binary, archive, and all auxiliary files; evidence is in `.runs/agent-npm-preparation/container-probe-02/`. Offline experience package request, no-package, and cleanup probes for both real CLIs also passed in the same batch, recorded under `.runs/agent-npm-preparation/claude-native-probe-01/` and `codex-native-probe-01/`. The full CPU regression suite passed (1,231 tests), along with task validation, generation, lockfile, and formatting checks; no real models were called and no GPU experiments were run. The first installation probe failed because source formatting ran concurrently and altered dynamic source reads—that original record is preserved in `container-probe-01/`; the final probe uses a self-contained script frozen at module load so subsequent formatting cannot alter running probe code.

2026-11-30 pre-npm historical verification (SDK channel): Across two non-root CPU containers using the same pinned PTB base image, the first downloaded from an empty cache and the second (`network=none`) hit the host cache; both verified CLI 2.1.277 and the pinned SHA-256, and repeated setup in each container reused the installed CLI. Evidence is in `.runs/claude-install-simplification/automatic-probe-01/`, with no model requests or GPU operations.

2026-11-25 four-source historical run (interface superseded by the automatic flow above): Using an existing local image in a non-root CPU container, verification covered local file preparation, cross-container cache hits, reuse of preinstalled and native CLIs, and version-mismatch rejection; pinned SDK 0.2.157 initially produced CLI 2.1.277 with the original preset hash, and the second offline container prepared from cache. Earlier download timeouts (before proxy forwarding) and mirror HTTP 403 records remain in place; the final run passed against upstream PyPI using the formal launcher's proxy forwarding. No model calls, training, or scoring were executed, and online first-time native installation was not verified separately.
