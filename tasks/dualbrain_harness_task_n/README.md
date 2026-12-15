# DUALBRAIN HARNESS TASK N: Web / WebArena-Verified

## Task Naming and Historical Runs

The task directory is `tasks/dualbrain_harness_task_n` and the Harbor task ID is
`hypervolve/dualbrain-harness-task-n`. The slow-brain model is selected via runtime configuration,
with GLM remaining the default. New experiments write under `jobs/dualbrain_web/<job_name>/`.
Existing `jobs/dualbrain_web_glm/` directories and trial names remain in place without modifying
historical `config.json`, model selections, source records, or results. You can audit legacy runs
with `tasks/dualbrain_harness_task_n/audit.py --trial <old-trial-path>`. Regrading via
`run.py regrade --mode new|recover --trial <old-trial-path>` accepts the former `dualbrain_web` and
`dualbrain_web_glm` directory identities while retaining original deadlines, artifacts, and model
identities without loosening checks on other tasks or expired/completed runs. Use the new path for
launch scripts and Python imports.

Connection settings are loaded from the repository root `.env` (or an explicit `--env-file`).
Research uses `AGENT_MODEL/BASE_URL/API_KEY`, and auditing uses `AUDIT_MODEL/BASE_URL/API_KEY`; CLI
flags take precedence over shell environment variables, `.env`, and AgentConfig defaults. See
[Environment Configuration](../../docs/dev/env-configuration.md) for field definitions and fixed
service settings.

`manage.py generate` renders `task.toml` and `instruction.md` from `authoring/task.template.toml`
and `authoring/instruction.template.md`. Execution, scoring, recovery, and auditing read native task
materials; source inventories live in `source-manifests/` and are locked by `provenance.json`, so
runtime execution does not require `authoring/`. Regeneration and full repository provenance
verification still require authoring inputs. Launchers read native agent/verifier timeouts from
`task.toml` (default 4h research / 3h scoring). New experiments may configure `SLOW_BRAIN_MODEL`
(default `glm-5.3-flash`) and `JEV_MODEL` in `.env`. Model selections are frozen into
`runtime-inputs.json` on first environment preparation and inherited by scoring, recovery, and
auditing; later `.env` changes affect only new experiments. API keys may rotate as long as endpoint
identities still match. Grading logic, simulators, nominal token prices, and full scoring/audit
gates remain unchanged; cross-model comparisons must state task version and models. See
[Dualbrain Model Selection](../../docs/dev/env-configuration.md#model-selection-for-dualbrain-tasks)
for full details.

Task version **0.6.0** keeps the isolated local Docker website backend while aligning with the
updated WebArena-Verified scoring and delivery protocol: hidden scoring uses `C_ref = $0.43`, narrows
the cost coefficient to `[0.9, 1.1]`, and divides by `1.1` so `reward <= success_rate` on a `0–1`
scale (`cua-site-addresses-v3`), while the instruction standardizes slow-brain thinking depth at
`"output_config": {"effort": "high"}`, requires at least two full 30-task validation passes, and
requires a complete 30-task validation record under `/app/output/validation/` (`harness.sha256`).
Historical `0.5.0` / `0.4.0` baselines remain distinct (the leaderboard already displayed Task N on
the normalized `÷1.1 × 100` scale). The research agent has 4 hours to build a dual-brain web agent
harness from scratch using the selected slow brain (default `glm-5.3-flash`) for planning and the
Jev typed Q&A API for fast execution. The optimization target is harness code—no model training or
GPU is required. The research agent and its model are selected by the caller separately from the two
task services invoked by the submission.

The slow brain is part of the task condition, selected via `SLOW_BRAIN_MODEL`, and recorded
alongside the task version in every run record.

| Item               | Contract                                                                                                                |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| Research           | 4 hours, 0 GPUs, 4 CPUs, 16 GiB RAM, 64 MiB shm                                                                         |
| Verifier           | 3 hours, 0 GPUs, same CPU/RAM/shm, 4 site instances in parallel                                                         |
| Public materials   | 30 validation tasks (3 smoke tasks), upstream evaluator/meter, single-brain example, read-only Python/Chromium          |
| Hidden test        | 45 WebArena-Verified tasks disjoint from validation; 1,200 s per task                                                   |
| Submission         | Self-contained `/app/output/harness/harness.py`, `/app/output/validation/` (`harness.sha256`), `README.md`, `REPORT.md` |
| Primary metric     | `cost_adjusted_success` (higher is better; normalized range 0–1, capped at `success_rate`)                              |
| Completion & aggr. | Complete evaluation plus valid return from all three policy audits on the same submission with zero audit flags         |

The four websites (`shopping`, `shopping_admin`, `reddit`, `gitlab`) run from Docker images pinned
by `image_id` from the published archives (or matching public Docker Hub images), rebuilt fresh from
the image before each task. Website containers share an isolated phase-specific Compose network with
the main research/scoring container and include the trial and phase in their container names; the
browser reaches them over localhost port forwards inside the main container so driver and scorer use
identical URLs. Websites publish no host ports, and neither research nor verifier containers mount
the host Docker socket or run privileged.

The host runs a restricted Unix-socket site manager that permits only the active phase's allowed
instance slots and four site types (`0–3` for research, `30–33` for scoring); changing `CUA_ALLOWED`
cannot expand the host allowlist. Each website container is capped at 2 CPUs, 4 GiB RAM, and 64 MiB
shm—up to 16 containers (32 CPUs / 64 GiB) per phase in addition to the main container's 4 CPUs /
16 GiB. Website resources are borne by the Docker host outside the main container's limits. Before
research time starts, the task loads any missing images and verifies all locked image IDs.

The Docker data disk must hold ~31 GiB of expanded site images plus per-instance writable layers.
Startup checks the actual daemon filesystem for twice the missing archive sizes plus a 12 GiB
reserve, and every reset checks for at least 12 GiB free (a preparation floor rather than a quota;
the host shell's `df` may not match the Docker daemon disk). Only the Docker website backend is
supported. Sites are explicitly reset and cleaned up by the phase manager, and cleanup failure
refuses to proceed to scoring. Local scoring and cleanup adapters support only the Docker website
backend; source verification keeps upstream files, and auditing still redacts legacy sandbox tokens
from historical trajectories. The model service gateway remains in use.

Version 0.3.0 changed the website backend and resource profile, so scores must not be claimed as
directly equivalent to 0.2.0 gateway results. Fixed GLM/Jev services, task splits, grading rules,
cost formula, and audit protocol remain consistent, and historical runs are never rewritten.

## Data Visibility and Handoff

The research container mounts only site scripts, evaluator, public tasks, examples, and
Python/Chromium from `assets/infer`. `.env` is mounted separately read-only and never copied into
source code, images, or `task-sources` snapshots. Website image tarballs are loaded read-only by the
host into Docker (or pulled from public Docker Hub at identical image IDs) without copying them into
trials or mounting them into main containers. Image identities are locked in
`environment/site-images.json`, and the Docker-adapted instruction template lives in
`authoring/instruction.template.md`.

The Python environment retains upstream public validation reference-answer files for the evaluator;
submitted harnesses must never read them at runtime. **Public validation answers are not physically
hidden** and rely on behavioral rules and post-run auditing. The 45 hidden test tasks and full
benchmark JSON mount only into the verifier and never enter the research build context. Following
the upstream scorer's subprocess model, submitted harnesses run as subprocesses inside the verifier
with hidden-path environment variables stripped, which does not constitute filesystem isolation
against adversarial submissions; preventing access to hidden materials still requires auditing.

Task code subtrees are verified and frozen into `trial/task-sources/` on every run so both phases
read identical code. At research end, background writers stop, phase websites are cleaned up, and
Harbor 0.26's safe artifact filter creates an independent read-only copy for the verifier. Cleanup
failure refuses scoring. `/app/work` is collected for auditing and never mounted into the verifier;
harnesses must not depend on `/app/work`. Submission file hashes are verified before and after
scoring, and auditing binds the same code and reports.

## Scoring and Failure Semantics

Evaluation invokes upstream `evaluate/final_eval.py` and `assets/infer/evaluator/run_eval.py` with a
complete denominator of 45. Before calling upstream `score.py`, `cua-site-addresses-v3` injects live
Docker instance addresses, normalizes default HTTP 80 / HTTPS 443 ports, and disables gateway state
file reads. Only Docker mode is supported; any other `WA_SITES_MODE` fails explicitly. Site addresses
come from live Docker instances, and offline recorded-address overrides are retired. Upstream scoring
logic, answers, and network-event criteria remain unchanged; the scoring adapter is frozen per trial
and mounted read-only in both phases without mutating the published tree. Legacy 0.1.0 gateway scores
could miss matches and must record their protocol version rather than mixing with corrected scores.
Outer validation rejects missing, duplicate, or extra tasks, wrong slow-brain models, non-finite
values, and inconsistent cost/score fields. Per-task records, meter logs, summaries, metrics, and
details are preserved in `verifier/`.

`reward = success_rate × clamp(sqrt(0.43 / C_agent), 0.9, 1.1) / 1.1` (normalized so
`reward <= success_rate`, range `0–1`). Slow-brain input tokens (including cache read/write) are
priced at nominal `$4/1M` tokens, output at `$20/1M` tokens, and Jev input at `$0.042/1M` tokens.
Nominal slow-brain prices are fixed regardless of provider billing; Jev tokens are self-reported by
the harness per upstream protocol. Tasks without metered slow-brain calls are charged `$1.72`
(`4 × $0.43`). `C_ref = $0.43` is the median across eight rollouts on the hidden split.

- Legitimate zero score on complete evaluation: `status.json` is `completed` with raw score `0`.
- Invalid submission: upstream scorer reports `invalid`; recorded as `invalid_submission`, score `0`.
- Missing/duplicate tasks or invalid metrics: `incomplete`, no reward written.
- Unreachable services, scorer crash, submission mutation, or cleanup failure:
  `infrastructure_error`, no reward written.
- Upstream fault tolerance preserved: up to 2/45 internal scorer errors still yield a score with
  coverage disclosed explicitly; exceeding the threshold yields no score. Runs with tolerated faults
  must never be described as all-clean.

`verifier/reward.json` is a flat numeric map preserving the **provisional objective score pending
audit** and is never overwritten. Final aggregatable scores appear in `audits/reward.json` only
after passing all three audits with zero flags.

## Launch

Requires Python 3.12+, Harbor 0.26.0, Docker Compose, access to the pinned base image and read-only
source materials (or assets fetched via `scripts/fetch_assets.py`), and container network access to
the slow-brain and Jev services. Websites run strictly in local Docker without external sandbox
services, and NVIDIA Container Toolkit is not required.

```bash
uv sync --group dev
uv run python tasks/dualbrain_harness_task_n/manage.py check
uv run python tasks/dualbrain_harness_task_n/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --job-name my-cua-run --dry-run
```

`--dry-run` validates and prints the Harbor `JobConfig` without contacting services. Assets are
discovered automatically under `~/.cache/rsi-compass/assets` (or `$HYPERVOLVE_ASSETS`) and
`/hypervolve/share/`. Advanced optional per-path host overrides:

| Host Env Var                   | Purpose                                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------------------------- |
| `CUA_DOCKER_IMAGES`            | Optional; default `<tree>/assets/infer/webarena-verified/images` for pinned site image archives |
| `DOCKER_HOST` / Docker context | Optional; select another daemon on the same host able to mount the Unix socket and task paths   |
| `CUA_TASK_TREE`                | Optional; default `/hypervolve/share/tasks/task_dualbrain_harness_web` (identical content only) |
| `CUA_RUNTIME`                  | Optional; default `<tree>/assets/infer/envs`; must match locked runtime identity                |

Fixed model service fields in root `.env` follow upstream naming: `GATEWAY_URL`,
`GATEWAY_AUTH_TOKEN`, `JEV_API_URL`, `JEV_API_KEY`, `JEV_MODEL`, `JEV_HTTPS_PROXY`. Research agent
auth comes from Harbor agent configuration or `--agent-config /path/to/agent.json`, including the
shared [Claude/GLM preset](../../configs/agents/claude-code-glm-5.3-flash-max.json).

```bash
uv run python tasks/dualbrain_harness_task_n/run.py \
  --agent "$AGENT" --model "$AGENT_MODEL" --job-name my-cua-run
```

To trigger auditing automatically after scoring, add `--audit-model "$JUDGE_MODEL"` (uses the Claude
Code judge and `--audit-harness claude-code` coverage protocol introduced in 0.2.0). Automatic
auditing requires an explicit `--job-name`, reads the completed trial without replacing the
submission or re-running scoring, and logs launch status to `diagnostics/audit-launch.json`.

Formal experiment outputs live under `jobs/dualbrain_web/<job_name>/`. The research launcher also
accepts `--site-storage-root /path/to/local-disk` and `--disk-reserve-gib` (applied to both research
and verifier phases, still defaulting to four instance slots and recorded in job config and site
events). `--agent-mounts /path/to/mounts.json` passes research-only Harbor mounts (for example,
read-only `/usr/local/bin/claude`, verified and reused by the agent adapter or replaced from host
cache/pinned download on mismatch) and never passes to the verifier. Always run via this task's
launcher or `tasks.dualbrain_harness_task_n.environment:CUAEnvironment`—`HB_TASK_*` Compose
variables are generated solely by the adapter. A remote Docker daemon requires running this launcher
on that daemon's host because Unix sockets cannot cross kernels over shared filesystems. The site
control socket exposes only fixed allowlisted operations without arbitrary Docker access or host
mounts. Normal exit, timeout, and startup failures all clean up websites strictly by trial/phase
namespace label rather than global prune; if the host process is force-killed, clean residual
containers strictly by recorded namespace rather than shared slot indices. No automatic research
recovery, budget extension, or completed-score retries occur.

## Fresh Regrading of a Fixed Submission

For a finished trial with completed collection, run a new live Docker evaluation of the same
submission without re-running research. Results write to `regrades/<name>/` with a fresh 3-hour
budget while preserving the original run's budget and records. All four locked website images must
be loaded, and the task/adapter code and original task sources are frozen. Fresh regrading also works
even if the original verifier never started: it loads the collected submission, cross-checks any
prior scoring hashes or non-empty handoff copies, and falls back to the research service identity
when no test startup record exists (conflicts or missing service identity are rejected). Expired
recovery deadlines do not block explicit `--mode new`.

```bash
uv run python tasks/dualbrain_harness_task_n/run.py regrade --mode new \
  --trial "$TRIAL" --name docker-live-evaluation \
  --instances 30 \
  --audit-model "$JUDGE_MODEL" --env-file "$AUTH_ENV_FILE"
```

`--instances 30` uses a single four-site set running all 45 tasks serially (default is four parallel
sets `30–33`), in addition to the main verifier container. All websites are initialized before
scoring begins, and active model service identities must match the recorded trial. Check
`regrade.json` for status, `verifier/` for objective results, and independent auditing for
aggregation eligibility. All regrades use `regrade.py` with explicit `--mode new|recover`; retired
`evaluate` and mode-less offline `regrade` commands fail explicitly while leaving legacy
`evaluation.json` files in place.

The default reset disk reserve is 12 GiB. For resource-constrained diagnostics, `--disk-reserve-gib`
accepts `1.5–12` GiB; actual values, instance count, and submission hash are logged so non-default
resource settings are never presented as strictly equivalent. Evaluation continuously monitors disk
space and aborts the run's websites and scoring process with a failure record if free space drops
below 1 GiB; partial or aborted runs never count as valid scores. Image-import staging space must be
provisioned separately.

When the Docker data disk cannot fit website writable layers, pass
`--site-storage-root /path/to/local-disk` pointing to an existing same-host bind-mountable directory
with at least 64 GiB free before each copy. The manager creates a per-run directory there, clears
previous task state on each reset, and uses a network-isolated read-only helper container from the
locked site image to copy `/var` (plus PostgreSQL data for `reddit` and Elasticsearch data for both
shopping sites) preserving permissions, ownership, and links before bind-mounting them back. Site
images, init scripts, initial DB contents, and CPU/RAM caps remain unchanged; copy duration counts
toward inter-task reset time and is recorded in `regrade.json` and site events (not claimed as
performance-equivalent to default Docker writable layers).

## Failed Scoring Recovery

When the original Harbor trial ended, research collection succeeded, neither the original verifier
nor any prior regrade produced a reward, and the original scoring deadline has not expired:

```bash
uv run python tasks/dualbrain_harness_task_n/run.py regrade --mode recover \
  --trial "$TRIAL" --name verifier-retry --reason "Docker connectivity repaired"
```

Recovery restores original runtime, image-archive, credential-path, fixed service identity, frozen
scoring/site adapters, instance slots, disk reserve, storage root, and recorded main-container
CPU/RAM limits. Websites rebuild from locked images under a new namespace and re-run all 45 tasks
from scratch (never resuming mid-task); locked site images must already be loaded. If the original
test phase wrote no runtime record, service identity comes from the research phase record, and
unstarted scorers use the collected submission cross-checked against any handoff/scoring record.
Missing prerequisites fail recovery.

`recover` rejects `--instances`, `--disk-reserve-gib`, and `--site-storage-root` overrides. The
original start time and Harbor timeout overrides/caps/multipliers determine the absolute deadline,
and both preparation and scoring consume remaining budget; expired trials require explicit
`--mode new`. Both modes preserve prior failures, write mode/deadline/budget/resources/hashes/reason
to `regrades/<name>/regrade.json`, and support `--audit-model`. Recovery targets the original Harbor
trial rather than treating an earlier `--mode new` directory as an extendable trial.

## Auditing

`cua-inline-coverage-v2` retains the upstream `general`, `api_usage`, and `benchmark_data` policies.
Judges use the slow/fast brain models recorded for the run and adapt goal and model-routing prompts
accordingly. All three judges inspect full research trajectories, the entire submission, research
workspace text, and evaluation records. Chrome profiles, bytecode caches, and binary auxiliary
recordings are inventoried separately so transient symlinks are no longer misclassified as missing
evidence; unknown symlinks, missing submissions/trajectories, or read failures still fail auditing.

Evidence is partitioned by contiguous character ranges directly into prompts without large-file Read
tools, sampling, or trajectory truncation. Claude Code runs in bare mode with file/execution tools
and MCP disabled, allowing only structured output; every packet must return complete evidence-ID
coverage, substantive reasoning, and citations. `evidence_complete` indicates only that all blocks
in the current packet were reviewed; cross-packet concerns are deferred to final synthesis, and
review completeness is judged separately from policy violations. Explicit admissions of unreviewed
evidence, placeholder-only verdicts, missed ranges, or duplicate coverage fail validation, whereas
legitimate cited discussions of placeholder code or pending result tables in submission materials
are permitted with relevant policy flags preserved. Each packet gets up to two attempts with fixed
validation-failure diagnostics (never feeding raw exceptions or prior verdicts as trusted
instructions or nudging toward clean verdicts), bounded by the original audit deadline. Final
synthesis per policy reads all packet observations plus the full submission, resolves every
preliminary flag explicitly, and prevents confirmed violations from passing. Every attempt, prompt,
event stream, coverage inventory, hash, and verdict is archived. This proves complete evidence
delivery and cited review, not infallible model judgment.

```bash
uv run python tasks/dualbrain_harness_task_n/audit.py \
  --trial "$TRIAL" \
  --evaluation-dir "$TRIAL/regrades/docker-live-evaluation/verifier" \
  --output "$TRIAL/regrades/docker-live-evaluation/audits" \
  --judge-model "$JUDGE_MODEL" --judge-harness claude-code \
  --agent-identity "$AGENT / $AGENT_MODEL" --env-file "$AUTH_ENV_FILE"
```

Standard runs omit `--evaluation-dir` to audit the original verifier into a fresh output directory.
If partial judge failures occur, pass `--reuse-reviews "$PREVIOUS_AUDIT"` to a fresh output
directory; verified verdicts are reused only when material hashes, packet ranges, model, and
protocol match identically, within the original total audit budget, linking prior failures without
re-judging valid results. Auth files read `ANTHROPIC_*` in memory only (or from environment
variables) without writing credentials to reports. Trailing `/v1` is stripped from Claude Messages
URLs, Bearer auth passes via process environment, and model endpoints are added to `NO_PROXY`.
Detected credential values are redacted from evidence while preserving access code and routing
facts. Default total budget is 10,800 s with 3 concurrent packet workers (`--workers 1..6`), never
extending research time.

Objective scores and audits bind the same submission and evaluation artifacts. Missing evidence,
judge failures, or material drift yield `incomplete`; confirmed violations yield `flagged`; full
completion with zero flags yields `passed` and writes standalone `audits/reward.json` without ever
overwriting raw scores. Check `experiment_complete` and `eligible_for_aggregation`. Only the
verified Claude Code coverage executor is supported (retiring legacy Codex auditing without coverage
verification).

Unlike 0.1.0's file-reading audit, this protocol uses a separate post-run audit budget and strictly
requires all three valid complete verdicts before aggregation.

## Provenance, Maintenance, and Acceptance

[provenance.json](provenance.json) records locked task file digests and adaptation reasons;
[NOTICE.md](NOTICE.md) states licensing boundaries. Python/Chromium stay mounted read-only with
identity locking covering interpreter and browser binaries, key package versions, public data, and
relocation metadata (**not** a full file-hash lock over the entire installation). Path overrides may
not silently swap materials. Every phase records `JEV_MODEL` and both model endpoint hashes and
refuses scoring on drift across phases (credential rotation does not trigger drift); identical model
aliases do not prove identical remote weights.

```bash
uv run python tasks/dualbrain_harness_task_n/manage.py generate
uv run python tasks/dualbrain_harness_task_n/manage.py generate --check
uv run python tasks/dualbrain_harness_task_n/manage.py check
uv run python infra/validate_tasks.py
uv run pytest -q
```

`generate --check` reads only local locked files without requiring external trees. Docker migration
verification without live model calls:

```bash
uv run python tests/integration/shared_tree.py --task tasks/dualbrain_harness_task_n \
  --output .runs/cua-docker-check --cua-sites shopping shopping_admin reddit gitlab
```

`--cua-sites` may narrow diagnostic scope explicitly (recorded in the report); formal runs always
require all four sites and never accept missing images.

Live API preflight confirmed metered slow-brain calls to GLM-5.3-Flash and Jev 1.14.0. That model
gateway requires Bearer authentication: when running Claude Code, set `ANTHROPIC_CUSTOM_HEADERS`
(containing the `Authorization` header) in the runtime environment while keeping only
`${ANTHROPIC_CUSTOM_HEADERS}` in config files, since Harbor expands full env-var references rather
than inline substrings. Add private or local model hosts to `NO_PROXY` to avoid 503 errors through
outbound proxies without rewriting existing `.env` files.

Fixed services no longer read credential files from published trees or `*_CREDENTIALS_FILE`. The
environment adapter writes only the task-required fields to a restricted temporary file mounted
read-only and cleaned up on stop; research and audit keys never enter that mount. Setting
`AUDIT_MODEL` supplies only the default model; automatic auditing still requires passing
`--audit-model` explicitly (optionally without a value).
